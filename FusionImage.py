from osgeo import gdal
import numpy as np

'''
return img(C,W,H)

'''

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
    # band1=dataset.GetRasterBand()
    # band_data=band1.ReadAsArray()
    data = dataset.ReadAsArray(xoff, yoff, data_width, data_height)
    geotrans = dataset.GetGeoTransform()
    proj = dataset.GetProjection()
    return data, width, height, bands, geotrans, proj


def readTif_byband(fileName, xoff=0, yoff=0, data_width=0, data_height=0):
    dataset = gdal.Open(fileName)
    if dataset == None:
        print(fileName + "文件无法打开")
    width = dataset.RasterXSize
    height = dataset.RasterYSize
    bands = dataset.RasterCount
    band_data = dataset.GetRasterBand(1).ReadAsArray()
    datatype = band_data.dtype
    if (data_width == 0 and data_height == 0):
        data_width = width
        data_height = height
    data = np.empty((bands, height, width), datatype)
    for band in range(bands):
        band_data = dataset.GetRasterBand(band + 1)
        band_data = band_data.ReadAsArray(xoff, yoff, data_width, data_height)
        data[band, :, :] = band_data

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
        dataset.GetRasterBand(i + 1).WriteArray(im_data[i])
    del dataset


if __name__ == '__main__':
    save_path = './merge.tif'
    img_patha = './Tiff_format/Shenza_Grass/image63453.tif'
    # 读取影像，波段太多readTif函数读不进来，需要按照波段读取
    imga, widtha, heighta, bandsa, geotransa, proja = readTif_byband(img_patha)
    # imga = np.moveaxis(imga, 0, 2)

    img_pathb = './Tiff_format/Shenza_Grass/NDVI.tif'
    imgb, widthb, heightb, bandsb, geotransb, projb = readTif(img_pathb)
    # imgb = np.moveaxis(imgb, 0, 2)

    imgb = np.expand_dims(imgb, 0)  # 升高维度
    save_data = np.concatenate((imga, imgb), axis=0)#NDVI拼接到最后一个通道
    print(save_data.shape)
    writeTiff(save_data, geotransa, proja, save_path)
    print("done!")
