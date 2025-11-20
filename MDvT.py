import argparse
import time
import torch.backends.cudnn as cudnn
import torch
from osgeo import gdal
from sklearn.decomposition import PCA
from sklearn.metrics import confusion_matrix, classification_report

from torch import nn
from einops import repeat
from einops.layers.torch import Rearrange
from module3d import ConvAttention, PreNorm, FeedForward, SepConv3d, MultiHeadAttention
from dilation_conv_model import ConvBNReLU,Transformer,InvertedResidual,ConvLayer,MobileViTBlock,MDvT
import numpy as np

import torch.utils.data as Data
import sys
from tqdm import tqdm
import matplotlib.pyplot as plt
from compare_models import HamidaEtAl as D3CNN
from compare_models import ViT



class AvgrageMeter(object):

    def __init__(self):
        self.reset()

    def reset(self):
        self.avg = 0
        self.sum = 0
        self.cnt = 0

    def update(self, val, n=1):
        self.sum += val * n
        self.cnt += n
        self.avg = self.sum / self.cnt


def calculate_attention_entropy(attns):
    """计算注意力图的熵"""
    if attns is None:
        return 0
    # 添加一个小的epsilon防止log(0)
    attns = attns + 1e-8
    # 计算熵 H(p) = -sum(p * log(p))
    entropy = -torch.sum(attns * torch.log(attns), dim=-1)
    # 返回批次和头的平均熵
    return entropy.mean().item()


def calculate_module_contribution(output, input):
    """计算模块的贡献度（输出与输入的L2范数差）"""
    if output is None or input is None:
        return 0
    # 确保输入和输出的形状可以进行相减
    if output.shape != input.shape:
        # 如果形状不匹配（例如通道数改变），则计算输出的范数作为贡献
        return torch.norm(output).item()
    
    contribution = torch.norm(output - input)
    return contribution.item()


def accuracy(output, target, topk=(1,)):
    maxk = max(topk)
    batch_size = target.size(0)
    _, pred = output.topk(maxk, 1, True, True)
    pred = pred.t()
    correct = pred.eq(target.view(1, -1).expand_as(pred))

    res = []
    for k in topk:
        correct_k = correct[:k].view(-1).float().sum(0)
        res.append(correct_k.mul_(100.0 / batch_size))
    return res, target, pred.squeeze()


def train_epoch(model, train_loader, criterion, optimizer):
    objs = AvgrageMeter()
    top1 = AvgrageMeter()
    attn_entropy_s1 = AvgrageMeter()
    attn_entropy_s2 = AvgrageMeter()
    attn_entropy_s3 = AvgrageMeter()
    
    # 为每个模块的贡献度创建 AvgrageMeter
    contributions = {
        'conv1': AvgrageMeter(),
        'stage1': AvgrageMeter(),
        'conv2': AvgrageMeter(),
        'stage2': AvgrageMeter(),
        'conv3': AvgrageMeter(),
        'stage3_embed': AvgrageMeter(),
        'stage3_trans': AvgrageMeter(),
        'mlp_head': AvgrageMeter()
    }

    tar = np.array([])
    pre = np.array([])
    train_loader = tqdm(train_loader, file=sys.stdout)
    for batch_idx, (batch_data, batch_target) in enumerate(train_loader):
        batch_data = batch_data.cuda()  # (32,200,25)
        batch_target = batch_target.cuda()

        optimizer.zero_grad()
        # 修改模型调用以接收贡献度
        batch_pred, (attn1, attn2, attn3), contrib_values = model(batch_data)  # (32,16)
        loss = criterion(batch_pred, batch_target)
        loss.backward()
        optimizer.step()

        prec1, t, p = accuracy(batch_pred, batch_target, topk=(1,))
        n = batch_data.shape[0]
        objs.update(loss.data, n)
        top1.update(prec1[0].data, n)
        
        attn_entropy_s1.update(calculate_attention_entropy(attn1), n)
        attn_entropy_s2.update(calculate_attention_entropy(attn2), n)
        attn_entropy_s3.update(calculate_attention_entropy(attn3), n)

        # 更新每个模块的贡献度
        for name, value in contrib_values.items():
            if name in contributions:
                contributions[name].update(value, n)

        tar = np.append(tar, t.data.cpu().numpy())
        pre = np.append(pre, p.data.cpu().numpy())
    
    avg_contributions = {name: meter.avg for name, meter in contributions.items()}
    return top1.avg, objs.avg, tar, pre, (attn_entropy_s1.avg, attn_entropy_s2.avg, attn_entropy_s3.avg), avg_contributions


def output_metric(tar, pre):
    matrix = confusion_matrix(tar, pre)
    classification = classification_report(tar, pre, digits=4)
    OA, AA_mean, Kappa, AA = cal_results(matrix)
    return OA, AA_mean, Kappa, AA, matrix, classification


def cal_results(matrix):
    shape = np.shape(matrix)
    number = 0
    sum = 0
    AA = np.zeros([shape[0]], dtype=np.float64)
    for i in range(shape[0]):
        number += matrix[i, i]
        AA[i] = matrix[i, i] / np.sum(matrix[i, :])
        sum += np.sum(matrix[i, :]) * np.sum(matrix[:, i])
    OA = number / np.sum(matrix)
    AA_mean = np.mean(AA)
    pe = sum / (np.sum(matrix) ** 2)
    Kappa = (OA - pe) / (1 - pe)
    return OA, AA_mean, Kappa, AA


def test_epoch(model, valid_loader, criterion, optimizer):
    objs = AvgrageMeter()
    top1 = AvgrageMeter()
    attn_entropy_s1 = AvgrageMeter()
    attn_entropy_s2 = AvgrageMeter()
    attn_entropy_s3 = AvgrageMeter()

    # 为每个模块的贡献度创建 AvgrageMeter
    contributions = {
        'conv1': AvgrageMeter(),
        'stage1': AvgrageMeter(),
        'conv2': AvgrageMeter(),
        'stage2': AvgrageMeter(),
        'conv3': AvgrageMeter(),
        'stage3_embed': AvgrageMeter(),
        'stage3_trans': AvgrageMeter(),
        'mlp_head': AvgrageMeter()
    }

    tar = np.array([])
    pre = np.array([])
    valid_loader = tqdm(valid_loader, file=sys.stdout)
    for batch_idx, (batch_data, batch_target) in enumerate(valid_loader):
        batch_data = batch_data.cuda()
        batch_target = batch_target.cuda()

        batch_pred, (attn1, attn2, attn3), contrib_values = model(batch_data)

        loss = criterion(batch_pred, batch_target)

        prec1, t, p = accuracy(batch_pred, batch_target, topk=(1,))
        n = batch_data.shape[0]
        objs.update(loss.data, n)
        top1.update(prec1[0].data, n)

        attn_entropy_s1.update(calculate_attention_entropy(attn1), n)
        attn_entropy_s2.update(calculate_attention_entropy(attn2), n)
        attn_entropy_s3.update(calculate_attention_entropy(attn3), n)

        # 更新每个模块的贡献度
        for name, value in contrib_values.items():
            if name in contributions:
                contributions[name].update(value, n)

        tar = np.append(tar, t.data.cpu().numpy())
        pre = np.append(pre, p.data.cpu().numpy())

    avg_contributions = {name: meter.avg for name, meter in contributions.items()}
    return top1.avg, objs.avg, tar, pre, (attn_entropy_s1.avg, attn_entropy_s2.avg, attn_entropy_s3.avg), avg_contributions


def mirror_hsi(height, width, band, input_normalize, patch=5):
    padding = patch // 2
    mirror_hsi = np.zeros((height + 2 * padding, width + 2 * padding, band), dtype=float)
    mirror_hsi[padding:(padding + height), padding:(padding + width), :] = input_normalize
    for i in range(padding):
        mirror_hsi[padding:(height + padding), i, :] = input_normalize[:, padding - i - 1, :]
    for i in range(padding):
        mirror_hsi[padding:(height + padding), width + padding + i, :] = input_normalize[:, width - 1 - i, :]
    for i in range(padding):
        mirror_hsi[i, :, :] = mirror_hsi[padding * 2 - i - 1, :, :]
    for i in range(padding):
        mirror_hsi[height + padding + i, :, :] = mirror_hsi[height + padding - 1 - i, :, :]

    print("**************************************************")
    print("patch is : {}".format(patch))
    print("mirror_image shape : [{0},{1},{2}]".format(mirror_hsi.shape[0], mirror_hsi.shape[1], mirror_hsi.shape[2]))
    print("**************************************************")
    return mirror_hsi


def chooose_train_and_test_point(train_data, num_classes):
    number_train = []
    pos_train = {}
    # -------------------------for train data------------------------------------
    for i in range(num_classes):
        each_class = []
        each_class = np.argwhere(train_data == i + 1)
        class1 = each_class[:(each_class.shape[0]), :]
        number_train.append(class1.shape[0])
        pos_train[i] = class1
    total_pos_train = pos_train[0]
    for i in range(1, num_classes):
        total_pos_train = np.r_[total_pos_train, pos_train[i]]  # (695,2)
    total_pos_train = total_pos_train.astype(int)

    return total_pos_train, number_train


def gain_neighborhood_band(x_train, band, band_patch, patch=5):
    nn = band_patch // 2
    pp = (patch * patch) // 2
    x_train_reshape = x_train.reshape(x_train.shape[0], patch * patch, band)
    x_train_band = np.zeros((x_train.shape[0], patch * patch * band_patch, band), dtype=float)
    x_train_band[:, nn * patch * patch:(nn + 1) * patch * patch, :] = x_train_reshape
    for i in range(nn):
        if pp > 0:
            x_train_band[:, i * patch * patch:(i + 1) * patch * patch, :i + 1] = x_train_reshape[:, :, band - i - 1:]
            x_train_band[:, i * patch * patch:(i + 1) * patch * patch, i + 1:] = x_train_reshape[:, :, :band - i - 1]
        else:
            x_train_band[:, i:(i + 1), :(nn - i)] = x_train_reshape[:, 0:1, (band - nn + i):]
            x_train_band[:, i:(i + 1), (nn - i):] = x_train_reshape[:, 0:1, :(band - nn + i)]
    for i in range(nn):
        if pp > 0:
            x_train_band[:, (nn + i + 1) * patch * patch:(nn + i + 2) * patch * patch, :band - i - 1] = x_train_reshape[
                                                                                                        :, :, i + 1:]
            x_train_band[:, (nn + i + 1) * patch * patch:(nn + i + 2) * patch * patch, band - i - 1:] = x_train_reshape[
                                                                                                        :, :, :i + 1]
        else:
            x_train_band[:, (nn + 1 + i):(nn + 2 + i), (band - i - 1):] = x_train_reshape[:, 0:1, :(i + 1)]
            x_train_band[:, (nn + 1 + i):(nn + 2 + i), :(band - i - 1)] = x_train_reshape[:, 0:1, (i + 1):]
    return x_train_band


def gain_neighborhood_pixel(mirror_image, point, i, patch=5):
    x = point[i, 0]
    y = point[i, 1]
    temp_image = mirror_image[x:(x + patch), y:(y + patch), :]
    return temp_image


def train_and_test_data(mirror_image, band, train_point, patch=5):
    x_train = np.zeros((train_point.shape[0], patch, patch, band), dtype=float)
    with tqdm(total=train_point.shape[0], file=sys.stdout) as pbar:
        for i in range(train_point.shape[0]):
            pbar.update(1)
            x_train[i, :, :, :] = gain_neighborhood_pixel(mirror_image, train_point, i, patch)
    print("x_train shape = {}, type = {}".format(x_train.shape, x_train.dtype))
    return x_train


def train_and_test_label(number_train, num_classes):
    y_train = []
    y_test = []
    y_true = []
    for i in range(num_classes):
        for j in range(number_train[i]):
            y_train.append(i)
    y_train = np.array(y_train)
    return y_train


def padwithzeros(X, margin=2):
    newX = np.zeros((X.shape[0] + 2 * margin, X.shape[1] + 2 * margin, X.shape[2]))
    x_offset = margin
    y_offset = margin
    newX[x_offset:X.shape[0] + x_offset, y_offset:X.shape[1] + y_offset, :] = X
    return newX


def creatCube(X, y, windowsize=25, removeZeroLabels=True):
    margin = int((windowsize - 1) / 2)
    zeroPaddedX = padwithzeros(X, margin=margin)
    patchesData = np.zeros((X.shape[0] * X.shape[1], windowsize, windowsize, X.shape[2]))
    print('patchesData.shape ', patchesData.shape)
    patchesLabels = np.zeros(X.shape[0] * X.shape[1])
    patchIndex = 0
    for r in range(margin, zeroPaddedX.shape[0] - margin):
        for c in range(margin, zeroPaddedX.shape[1] - margin):
            patch = zeroPaddedX[r - margin:r + margin + 1, c - margin:c + margin + 1]
            patchesData[patchIndex, :, :, :] = patch
            patchesLabels[patchIndex] = y[r - margin, c - margin]
            patchIndex = patchIndex + 1
    if removeZeroLabels:
        patchesData = patchesData[patchesLabels > 0, :, :, :]
        patchesLabels = patchesLabels[patchesLabels > 0]
        patchesLabels -= 1
        return patchesData, patchesLabels


def pca_change(X, num_components=10):
    print(f'X.shape{X.shape}')
    newX = np.reshape(X, (-1, X.shape[2]))
    print(f'newX.shape{newX.shape}')
    pca = PCA(n_components=num_components, whiten=True)
    newX = pca.fit_transform(newX)
    print(f'newX2.shape{newX.shape}')
    newX = np.reshape(newX, (X.shape[0], X.shape[1], num_components))
    return newX


def divide_train_and_test_point(train_data, num_classes):
    number_train = []
    pos_train = {}
    train1 = []
    t1_lab = {}
    # -------------------------for train data------------------------------------
    for i in range(num_classes):
        each_class = []
        each_class = np.argwhere(train_data == i + 1)
        #  Note that Honghu 15 Hanchuan 10 Loukou 10
        class1 = each_class[:int(each_class.shape[0] / 15), :]
        train1.append(class1.shape[0])
        t1_lab[i] = class1
    total_t1_lab = t1_lab[0]
    # total_t2_lab = t2_lab[0]
    for i in range(1, num_classes):
        # total_pos_train = np.r_[total_pos_train, pos_train[i]] #(695,2)
        total_t1_lab = np.r_[total_t1_lab, t1_lab[i]]  # (695,2)
        # total_t2_lab = np.r_[total_t2_lab, t2_lab[i]] #(695,2)

    # total_pos_train = total_pos_train.astype(int)
    total_t1_lab = total_t1_lab.astype(int)
    # total_t2_lab = total_t2_lab.astype(int)

    return total_t1_lab, train1


def draw_acc_loss(train_acc_list, train_loss_list, valida_acc_list, valida_loss_list, epoch, url):
    plt.style.use("ggplot")
    # plt.rc('font', family='Times New Roman')

    plt.figure(figsize=(12, 6), dpi=500)
    accuracy = plt.subplot(121)
    plt.plot(np.linspace(1, epoch, len(train_acc_list)), train_acc_list, color='green', label="train_acc")
    plt.plot(np.linspace(1, epoch, len(valida_acc_list)), valida_acc_list, color='deepskyblue', label="test_acc")
    plt.xlabel('epoch')
    plt.ylabel('acc')
    plt.legend(loc='best')
    loss = plt.subplot(122)
    plt.plot(np.linspace(1, epoch, len(train_loss_list)), train_loss_list, color='red', label="train_loss")

    plt.plot(np.linspace(1, epoch, len(valida_loss_list)), valida_loss_list, color='gold', label="test_loss")
    plt.xlabel('epoch')
    plt.ylabel('loss')
    plt.legend(loc='best')
    plt.tight_layout()
    plt.savefig(url + "_acc_loss.png", format='png')
    plt.show()


class Drawdataset(Data.Dataset):
    def __init__(self, image, index, patch):
        self.image_mir = image
        self.index = index
        self.patch = patch

    # 获取数据操作
    def __getitem__(self, index):
        patchimg = gain_neighborhood_pixel(mirror_image, self.index, index, self.patch)

        return torch.from_numpy(patchimg).type(torch.FloatTensor).unsqueeze(0)

    # 数据集数量
    def __len__(self):
        return len(self.index)


def draw_allresult(labels,palette):
    num_class = np.max(labels) + 1
    row = labels.shape[0]
    col = labels.shape[1]
    X_result = np.zeros((row * col, 3))
    labels=np.reshape(labels,row * col)
    for i in range(0, num_class):
        X_result[np.where(labels == i), 0] = palette[i, 0]
        X_result[np.where(labels == i), 1] = palette[i, 1]
        X_result[np.where(labels == i), 2] = palette[i, 2]
    X_result = np.reshape(X_result, (row, col, 3))
    return X_result


if __name__ == "__main__":
    parser = argparse.ArgumentParser("HSI")
    parser.add_argument('--dataset', choices=['HanChuan', 'LongKou', 'HongHu06', 'ShenzaGrass63453_sameWHU8000_c02', 'ShenzaWetland'], default='ShenzaGrass63453_sameWHU8000_c02',
                        help='dataset to use')
    parser.add_argument('--flag_test', choices=['draw', 'train', 'train loss and acc'], default='train', help='testing mark')
    parser.add_argument('--model', choices=['ViT', 'CVT', 'Cvt3D','MDACVT','3DCNN'], default='MDACVT', help='model choice')
    parser.add_argument('--mode', choices=['ViT', 'CAF'], default='ViT', help='mode choice')
    parser.add_argument('--gpu_id', default='0', help='gpu id')
    parser.add_argument('--seed', type=int, default=0, help='number of seed')
    parser.add_argument('--batch_size', type=int, default=16, help='number of batch size')
    parser.add_argument('--test_freq', type=int, default=10, help='number of evaluation')
    parser.add_argument('--patches', type=int, default=15, help='number of patches')
    parser.add_argument('--num_classes', type=int, default=5, help='number of class')
    parser.add_argument('--band_patches', type=int, default=1, help='number of related band')
    parser.add_argument('--epoches', type=int, default=100, help='epoch number')
    parser.add_argument('--learning_rate', type=float, default=5e-4, help='learning rate')
    parser.add_argument('--gamma', type=float, default=0.9, help='gamma')
    parser.add_argument('--weight_decay', type=float, default=0, help='weight_decay')
    # parser.add_argument('--classes', type=int, default=22, help='category')
    args = parser.parse_args()
    # Parameter Setting
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed(args.seed)
    cudnn.deterministic = True
    cudnn.benchmark = True
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print("---------------------dataset={0}---model={1}----model={2}------------------".format(args.dataset, args.model,
                                                                                              args.mode))
    url = "./model/ModelParameter/" + str(args.dataset) + "_" + str(args.model) + "_epoches_" + str(
        args.epoches) + "patches_" + str(args.patches)
    model_path = url + ".pt"
    file_name = url + ".txt"

    data_hsi = np.transpose(gdal.Open("./Tiff_format/Shenza_Grass/Total_research_area.tif").ReadAsArray(), #WHU-Hi-HongHu/WHU-Hi-HongHu.tif
                            axes=[1, 2, 0])
    data_hsi = pca_change(data_hsi, 100)
    height, width, band = data_hsi.shape
    train_meta = gdal.Open(
        "./Tiff_format/Shenza_Grass/Training samples and test samples/image_gt63453_train8000.tif").ReadAsArray()  #WHU-Hi-HongHu/Training samples and test samples/Train300.tif
    test_meta = gdal.Open(
        "./Tiff_format/Shenza_Grass/Training samples and test samples/image_gt63453_test8000.tif").ReadAsArray()  #WHU-Hi-HongHu/Training samples and test samples/Test300.tif
    mirror_image = padwithzeros(data_hsi, margin=int((args.patches - 1) / 2))
    print("------------mirror_image={}------------".format(mirror_image.shape))
    total_train, number_train = chooose_train_and_test_point(train_meta, num_classes=args.num_classes)
    print(total_train.shape)
    print("------------number_train={}------------".format(number_train))
    # Reduce the sample size of the test set to cope with the lack of memory, you can modify it yourself
    total_test, number_test = divide_train_and_test_point(test_meta, num_classes=args.num_classes)
    print("------------total_test={}------------".format(total_test.shape))
    print("------------number_test={}------------".format(number_test))

    x_train_band = train_and_test_data(mirror_image, data_hsi.shape[2], total_train, patch=args.patches)
    x_test_band = train_and_test_data(mirror_image, data_hsi.shape[2], total_test, patch=args.patches)
    y_train_band = train_and_test_label(number_train, num_classes=args.num_classes)
    y_test_band = train_and_test_label(number_test, num_classes=args.num_classes)
    #     shape--> （batch_size, 1, height ,weight, channel）
    x_train = torch.from_numpy(x_train_band).type(torch.FloatTensor).unsqueeze(1)
    y_train = torch.from_numpy(y_train_band).type(torch.LongTensor)
    Label_train = Data.TensorDataset(x_train, y_train)
    x_test = torch.from_numpy(x_test_band).type(torch.FloatTensor).unsqueeze(1)
    y_test = torch.from_numpy(y_test_band).type(torch.LongTensor)
    Label_test = Data.TensorDataset(x_test, y_test)

    label_train_loader = Data.DataLoader(Label_train, batch_size=32, shuffle=True)
    label_test_loader = Data.DataLoader(Label_test, batch_size=32, shuffle=True)

    # img = torch.ones([1, 3, 224, 224]).to(device)
    # ----------------------------------------------------------------------
    model = MDvT(image_size=args.patches, channels=band, num_classes=args.num_classes, mode=args.mode).cuda()
    ###3DCNN
    #model=D3CNN(input_channels=band,n_classes=args.num_classes,patch_size=args.patches).cuda()
    ###VIT
    #model = ViT(image_size=args.patches, channel=band, num_classes=args.num_classes, dim=128, depth=6, heads=16, mlp_dim=512).cuda()

    parameters = filter(lambda p: p.requires_grad, model.parameters())
    parameters = sum([np.prod(p.size()) for p in parameters]) / 1_000_000
    print('Trainable Parameters: %.3fM' % parameters)

    criterion = nn.CrossEntropyLoss().cuda()
    # optimizer
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    # optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=args.epoches // 10, gamma=args.gamma)
    tic = time.time()
    # include train and test
    if args.flag_test == 'train':
        tic = time.time()
        # 清空之前的日志文件
        with open(file_name, 'w') as f:
            f.write("Epoch,Test Loss,Test Acc,OA,AA,Kappa,Entropy_S1,Entropy_S2,Entropy_S3,C_conv1,C_stage1,C_conv2,C_stage2,C_conv3,C_s3_embed,C_s3_trans,C_mlp\n")

        for epoch in range(args.epoches):

            # train modeltrain
            model.train()
            train_acc, train_obj, tar_t, pre_t, (train_e1, train_e2, train_e3), train_contrib = train_epoch(model, label_train_loader, criterion, optimizer)

            print("Epoch: {:03d} train_loss: {:.4f} train_acc: {:.4f} | Entropies: S1={:.4f}, S2={:.4f}, S3={:.4f}"
                  .format(epoch + 1, train_obj, train_acc, train_e1, train_e2, train_e3))
            
            contrib_log_str = " | Contributions: " + ", ".join([f"{k}={v:.4f}" for k, v in train_contrib.items()])
            print(contrib_log_str)


            if ((epoch + 1) % args.test_freq == 0):
                model.eval()
                with torch.no_grad():
                    test_acc2, test_obj2, tar_v, pre_v, (test_e1, test_e2, test_e3), test_contrib = test_epoch(model, label_test_loader, criterion, optimizer)
                    OA2, AA_mean2, Kappa2, AA2, matrix, classification = output_metric(tar_v, pre_v)
                    print("Epoch: {:03d} test_loss: {:.4f} test_acc: {:.4f} OA: {:.4f} AA: {:.4f} Kappa: {:.4f} | Entropies: S1={:.4f}, S2={:.4f}, S3={:.4f}"
                          .format(epoch + 1, test_obj2, test_acc2, OA2, AA_mean2, Kappa2, test_e1, test_e2, test_e3))
                    
                    test_contrib_log_str = " | Test Contributions: " + ", ".join([f"{k}={v:.4f}" for k, v in test_contrib.items()])
                    print(test_contrib_log_str)

                    # 将每轮测试结果追加到日志文件
                    with open(file_name, 'a') as f:
                        contrib_vals = ",".join(map(str, [f"{v:.4f}" for v in test_contrib.values()]))
                        log_line = f"{epoch + 1},{test_obj2:.4f},{test_acc2:.4f},{OA2:.4f},{AA_mean2:.4f},{Kappa2:.4f},{test_e1:.4f},{test_e2:.4f},{test_e3:.4f},{contrib_vals}\n"
                        f.write(log_line)

            scheduler.step()

        toc = time.time()
        torch.save(model.state_dict(), model_path)
        print("Running Time: {:.2f}".format(toc - tic))
        print("**************************************************")
        # 读取最后一次测试的结果用于最终显示和写入详细信息
        with open(file_name, 'r') as f:
            lines = f.readlines()
            if len(lines) > 1:
                last_line = lines[-1].strip().split(',')
                final_OA = float(last_line[3])
                final_AA = float(last_line[4])
                final_Kappa = float(last_line[5])
                print("Final result from last test epoch:")
                print("OA: {:.4f} | AA: {:.4f} | Kappa: {:.4f}".format(final_OA, final_AA, final_Kappa))
        
        # 写入最后的详细分类报告
        with open(file_name, 'a') as x_file:
            x_file.write('\n\n--- Final Detailed Report ---\n')
            x_file.write('Classification Report:\n{}\n'.format(classification))
            x_file.write('Confusion Matrix:\n{}\n'.format(matrix))
            x_file.write('Total Running Time: {:.2f} seconds\n'.format(toc - tic))

        print("-------------txt finish-------------------")

    # include train and test
    elif args.flag_test == 'train loss and acc':
            tic = time.time()
            train_acc_list = []
            valida_acc_list = []
            train_loss_list = []
            valida_loss_list = []
            
            # 清空之前的日志文件
            with open(file_name, 'w') as f:
                f.write("Epoch,Test Loss,Test Acc,OA,AA,Kappa,Entropy_S1,Entropy_S2,Entropy_S3,C_conv1,C_stage1,C_conv2,C_stage2,C_conv3,C_s3_embed,C_s3_trans,C_mlp\n")

            for epoch in range(args.epoches):

                # train modeltrain
                model.train()
                train_acc, train_obj, tar_t, pre_t, (train_e1, train_e2, train_e3), train_contrib = train_epoch(model, label_train_loader, criterion, optimizer)
                scheduler.step()
                train_acc_list.append(train_acc)
                train_loss_list.append(train_obj)

                print("Epoch: {:03d} train_loss: {:.4f} train_acc: {:.4f} | Entropies: S1={:.4f}, S2={:.4f}, S3={:.4f}"
                      .format(epoch + 1, train_obj, train_acc, train_e1, train_e2, train_e3))
                
                contrib_log_str = " | Contributions: " + ", ".join([f"{k}={v:.4f}" for k, v in train_contrib.items()])
                print(contrib_log_str)

                if ((epoch + 1) % args.test_freq == 0):
                    model.eval()
                    with torch.no_grad():
                        test_acc2, test_obj2, tar_v, pre_v, (test_e1, test_e2, test_e3), test_contrib = test_epoch(model, label_test_loader, criterion, optimizer)
                        OA2, AA_mean2, Kappa2, AA2, matrix, classification = output_metric(tar_v, pre_v)
                        print(
                            "Epoch: {:03d} test_loss: {:.4f} test_acc: {:.4f} OA: {:.4f} AA: {:.4f} Kappa: {:.4f} | Entropies: S1={:.4f}, S2={:.4f}, S3={:.4f}"
                            .format(epoch + 1, test_obj2, test_acc2, OA2, AA_mean2, Kappa2, test_e1, test_e2, test_e3))
                        
                        test_contrib_log_str = " | Test Contributions: " + ", ".join([f"{k}={v:.4f}" for k, v in test_contrib.items()])
                        print(test_contrib_log_str)

                        valida_acc_list.append(test_acc2)
                        valida_loss_list.append(test_obj2)

                        # 将每轮测试结果追加到日志文件
                        with open(file_name, 'a') as f:
                            contrib_vals = ",".join(map(str, [f"{v:.4f}" for v in test_contrib.values()]))
                            log_line = f"{epoch + 1},{test_obj2:.4f},{test_acc2:.4f},{OA2:.4f},{AA_mean2:.4f},{Kappa2:.4f},{test_e1:.4f},{test_e2:.4f},{test_e3:.4f},{contrib_vals}\n"
                            f.write(log_line)

            toc = time.time()
            torch.save(model.state_dict(), model_path)
            print("Running Time: {:.2f}".format(toc - tic))
            print("**************************************************")
            # 读取最后一次测试的结果用于最终显示
            with open(file_name, 'r') as f:
                lines = f.readlines()
                if len(lines) > 1:
                    last_line = lines[-1].strip().split(',')
                    final_OA = float(last_line[3])
                    final_AA = float(last_line[4])
                    final_Kappa = float(last_line[5])
                    print("Final result from last test epoch:")
                    print("OA: {:.4f} | AA: {:.4f} | Kappa: {:.4f}".format(final_OA, final_AA, final_Kappa))

            # 写入最后的详细分类报告
            with open(file_name, 'a') as x_file:
                x_file.write('\n\n--- Final Detailed Report ---\n')
                x_file.write('Classification Report:\n{}\n'.format(classification))
                x_file.write('Confusion Matrix:\n{}\n'.format(matrix))
                x_file.write('Total Running Time: {:.2f} seconds\n'.format(toc - tic))
                
            print("-------------txt finish-------------------")
            draw_acc_loss(train_acc_list, train_loss_list, valida_acc_list, valida_loss_list, args.epoches, url)

    # drawmap
    elif args.flag_test == 'draw':

        model.load_state_dict(torch.load('./model/ModelParameter/ShenzaGrass63453_sameWHU8000_MDACVT_epoches_100patches_15.pt'))
        # total_draw, number_draw = chooose_train_and_test_point(np.ones(train_meta.shape), num_classes=5)
        total_draw, number_draw = chooose_train_and_test_point(np.ones((height,width)), num_classes=5)
        colormap = np.array(
            [
             # [0.996108949416342, 0, 0],
             # [0.996108949416342, 0.996108949416342, 0.996108949416342],
             # [0.687510490577554, 0.187502861066606, 0.375005722133211],
             [0.996108949416342, 0.996108949416342, 0],
             [0, 0, 0.996108949416342],
             [0, 0.996108949416342, 0],
             [0.996108949416342, 0, 0],
             [0.501960787377737, 0.164705889905394, 0.164705889905394]
             #[0, 0, 0]
             #[0,0,0]
             # [0.996108949416342, 0.496101319905394, 0.312504768444343],
             #[0, 0.800793469138628, 0]
             # [0, 0.542977035172045, 0],
             #[0, 0, 0.996108949416342],
             #[0.496101319905394, 0.996108949416342, 0.828137636377508],

             # [0.625009536888685, 0.125001907377737, 0.937514305333028],
             # [0.843762874799725, 0.746105134660868, 0.843762874799725],
             # [0, 0, 0.996108949416342],
             # [0, 0, 0.542977035172045],
             # [0.851575494010834, 0.437506675822080, 0.835950255588617],
             # [0.625009536888685, 0.320317387655451, 0.175783932249943],
             # [0, 0.996108949416342, 0.996108949416342],
             # [0.996108949416342, 0.644541084916457, 0],
             # [0.496101319905394, 0.996108949416342, 0],
             # [0.542977035172045, 0.542977035172045, 0],
             # [0, 0.542977035172045, 0.542977035172045],
             # [0.800793469138628, 0.707042038605325, 0.800793469138628],
             # [0.929701686121920, 0.601571679255360, 0]
             ])

        draw_dataset = Drawdataset(mirror_image, total_draw, args.patches)
        draw_lorder = Data.DataLoader(draw_dataset, batch_size=128, shuffle=False)
        pred_draw = []
        model.eval()
        for img in draw_lorder:
            img = img.cuda()
            pred, _ = model(img)
            pred = pred.detach().cpu().numpy()
            pred_draw.extend(pred.argmax(axis=1))

        pred_draw = np.array(pred_draw)
        pred_draw = np.reshape(pred_draw, (height,width))
        np.save('./model/PredNumpy/pred_shenzagrass63453_sameWHU8000_TotalArea.npy',pred_draw)
        map = draw_allresult(pred_draw, colormap)

        #
        plt.imsave(
            './model/ClassificationImage/resmap_shenzagrass63453_sameWHU8000_TotalaArea.png',map)

        print("done:")  # [B, num_classes]
