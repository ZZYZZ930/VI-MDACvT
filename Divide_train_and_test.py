import os
from osgeo import gdal
import numpy as np


def sampling(ground_truth, train_proportion=0.1, train_list=[], seed=666):
    random_state = np.random.RandomState(seed=seed)
    train = {}
    val = {}
    test = {}
    labels_loc = {}
    m = np.max(ground_truth)
    for i in range(m):
        indexes = [
            j for j, x in enumerate(ground_truth.ravel().tolist())
            if x == i + 1
        ]
        random_state.shuffle(indexes)

        labels_loc[i] = indexes
        if train_list:
            nb_val = train_list[i]
            nb_val = min(int(len(indexes) // 2), nb_val)
        else:
            if train_proportion != 1:
                nb_val = max(int((train_proportion) * len(indexes)), 5)
            else:
                nb_val = 0
        train[i] = indexes[:int(nb_val * 1)]
        val[i] = indexes[int(nb_val * 1):nb_val]
        test[i] = indexes[nb_val:]
    train_indexes = []
    val_indexes = []
    test_indexes = []
    for i in range(m):
        train_indexes += train[i]
        val_indexes += val[i]
        test_indexes += test[i]
    random_state.shuffle(train_indexes)
    random_state.shuffle(val_indexes)
    random_state.shuffle(test_indexes)

    train_idx = np.array(train_indexes)
    test_idx = np.array(test_indexes)
    val_idx = np.array(val_indexes)
    drawlabel_idx = np.array(train_indexes + test_indexes)
    drawall_idx = np.array([j for j, x in enumerate(ground_truth.ravel().tolist())])
    return train_idx, test_idx, val_idx, drawlabel_idx, drawall_idx


def readTif(fileName, xoff=0, yoff=0, data_width=0, data_height=0):
    dataset = gdal.Open(fileName)
    if dataset == None:
        print(fileName + "文件无法打开")
    width = dataset.RasterXSize
    height = dataset.RasterYSize
    bands = dataset.RasterCount
    if (data_width == 0 and data_height == 0):
        data_width = width
        data_height = height
    data = dataset.ReadAsArray(xoff, yoff, data_width, data_height)
    geotrans = dataset.GetGeoTransform()
    proj = dataset.GetProjection()
    return data, width, height, bands, geotrans, proj


def writeTiff(im_data, im_geotrans, im_proj, path):
    if 'int8' in im_data.dtype.name:
        datatype = gdal.GDT_Byte
    elif 'int16' in im_data.dtype.name:
        datatype = gdal.GDT_UInt16
    else:
        datatype = gdal.GDT_Float32
    if len(im_data.shape) == 3:
        im_bands, im_height, im_width = im_data.shape
    elif len(im_data.shape) == 2:
        im_data = np.array([im_data])
        im_bands, im_height, im_width = im_data.shape

    # create file
    driver = gdal.GetDriverByName("GTiff")
    dataset = driver.Create(path, int(im_width), int(im_height), int(
        im_bands), datatype, options=["TILED=YES", "COMPRESS=LZW"])
    if (dataset != None):
        dataset.SetGeoTransform(im_geotrans)  # Affine transformation
        dataset.SetProjection(im_proj)  # project
    for i in range(im_bands):
        dataset.GetRasterBand(i+1).WriteArray(im_data[i])
    del dataset


path='./Tiff_format/data/FusionImage_gt63453.tif'

data, width, height, bands, geotrans, proj=readTif(path)

#data[data==0]=4
data_reshape=np.reshape(data,-1)
data_test=data_reshape.copy()
data_train=data_reshape.copy()
train_idx, test_idx, val_idx, drawlabel_idx, drawall_idx=sampling(data_reshape,0.1)

data_test[train_idx]=0
data_train[test_idx]=0
data_test=np.reshape(data_test,data.shape)
data_train=np.reshape(data_train,data.shape)

writeTiff(data_test,geotrans, proj,'FusionImage_gt_test63453.tif')
writeTiff(data_train,geotrans, proj,'FusionImage_gt_train63453.tif')