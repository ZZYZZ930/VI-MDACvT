import cv2
import numpy as np
import math as m

def get_min_index(vector):
    min_num=vector[0]
    min_index=0
    for p in range(vector.shape[0]):
        if vector[p]<min_num:
            min_index=p
            min_num=vector[p]
    return min_index

def color_distance(color1,color2):
    b1,g1,r1=color1
    b2,g2,r2=color2
    r_mean=(r1+r2)/2
    dR=abs(r1-r2)
    dG=abs(g1-g2)
    dB=abs(b1-b2)
    distance=m.sqrt((2+r_mean/256)*dR*dR+4*dG*dG+(2+(255-r_mean)/256)*dB*dB)
    return distance
##########################
img=cv2.imread("./model/ClassificationImage/resmap_shenzagrass63453_sameWHU8000.png'")#这里写同文件夹下的目标图片名
##########################
standards = np.array([[0.996108949416342, 0.996108949416342, 0],
                     [0, 0, 0.996108949416342],
                     [0, 0.996108949416342, 0],
                     [0.996108949416342, 0, 0],
                     [0.501960787377737, 0.164705889905394, 0.164705889905394]])#这里写基准颜色
#按BGR的顺序（注意不是RGB，因为opencv默认格式是BGR）
#按照同样的格式可以加任意多种颜色，每个像素点会归类到颜色距离最近的一个颜色中
##########################
cnt = np.zeros((standards.shape[0]), dtype=np.int)
check_imgs = np.zeros((standards.shape[0], img.shape[0], img.shape[1], 3))

for i in range(img.shape[0]):
    for j in range(img.shape[1]):
        tmp_vector = np.zeros_like(cnt, dtype=np.float)
        for color_index in range(standards.shape[0]):
            tmp_vector[color_index] = color_distance(standards[color_index], img[i][j])
        min_distance_index = get_min_index(tmp_vector)
        cnt[min_distance_index] += 1
        check_imgs[min_distance_index][i][j] = standards[min_distance_index]

for i in range(check_imgs.shape[0]):
    cv2.imwrite(str(i)+'.png', check_imgs[i])
    print('颜色', list(standards[i]), cnt[i], '占比', cnt[i]/cnt.sum()*100, '%')