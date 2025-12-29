import os
# 备注：CUDA的安装路径
# 备注：opencv_contrib_cuda的安装路径
# os.add_dll_directory('C:\\Program Files\\NVIDIA GPU Computing Toolkit\\CUDA\\v12.0\\bin')

os.add_dll_directory(r'D:\Program Files\CUDA_manage\CUDA12.1\CUDA02\bin')
os.add_dll_directory(r'D:\Program Files\opencv_contrib_cuda_4.8.0.20230804_win_amd64\x64\vc17\bin')

import cv2
print(f'OpenCV: {cv2.__version__} for python installed and working')

import heapq
import numpy as np

from matplotlib import image, pyplot as plt

import math
import pandas as pd
import tifffile as TIFF

from osgeo import gdal

import time
import matplotlib.pyplot as plt
# 导入对应模块

def tiffread1(flie_path):

    image = TIFF.imread(flie_path)

    image[image < 0] = 0

    image1 = (image - np.min(image)) / (np.max(image) - np.min(image)) * 255

    return image1

# TIF 文件读取函数 读取为 8 bit 影像

def tiffread(flie_path):

    image = TIFF.imread(flie_path)

    image[image < 0] = 0

    image1 = (image - np.min(image)) / (np.max(image) - np.min(image)) * 4095

    return image1

# TIF 文件读取函数 读取为 12 bit 影像

def read_image_as_numpy(image_path, is_mask=False):
    # 使用gdal读取图像
    dataset = gdal.Open(image_path)
    image = dataset.ReadAsArray()

    # 如果是掩膜图像，转换为二值图像（0和255之间）
    if is_mask:
        # 确保掩膜图像为二值图像
        image = (image > 0).astype(np.uint8)  # 转换为二值图像
    else:
        # 如果图像是三维（彩色图像），转换为灰度图像
        if len(image.shape) == 3:
            # 将RGB图像转换为灰度图像
            image = cv2.cvtColor(image.transpose(1, 2, 0), cv2.COLOR_RGB2GRAY)  # 先转置再转换颜色
    return image



def image_equalist_cloud(image_1, image_1_test):

    image1_1D = image_1_test.flatten()

    image1_1D = np.delete(image1_1D, np.where(image1_1D == 0))

    image1_1D_len = image1_1D.shape[0]

    image1_1D_int = (image1_1D + 0.5).astype(int)

    PSK_1 = np.zeros(4096)

    for i in range(image1_1D_len):
        PSK_1[(image1_1D_int[i])] += 1

    PSK_1 = [PSK_1[i] / image1_1D_len for i in range(4096)]

    CDF_1 = np.zeros(4096)

    CDF_1[0] = PSK_1[0]

    for i in range(4095):
        CDF_1[i + 1] = CDF_1[i] + PSK_1[i + 1]

    image1_1D_final = image_1.flatten()

    image1_1D_final_len = image1_1D_final.shape[0]

    image1_1D_final_int = (image1_1D_final + 0.5).astype(int)

    image1_1D_re = np.array([4095 * CDF_1[image1_1D_final_int[i]] / 16 for i in range(len(image1_1D_final))])

    image1 = image1_1D_re.reshape((image_1.shape[0], image_1.shape[1]))

    return image1

# 直方图均衡化函数


def image_matching_cloud(image1, image2, image_mask_use_1, image_mask_use_2, n_octave, n_octavelayers):
    akaze = cv2.AKAZE_create(nOctaves=n_octave, nOctaveLayers=n_octavelayers)

    X_s = []
    Y_s = []
    X_f = []
    Y_f = []

    image_match_1 = image1
    image_match_2 = image2
    image_mask_use_1 = read_image_as_numpy(image_mask_use_1, is_mask=True)
    image_mask_use_2 = read_image_as_numpy(image_mask_use_2, is_mask=True)

    kp1, des1 = akaze.detectAndCompute(image_match_1, None)
    kp2, des2 = akaze.detectAndCompute(image_match_2, None)

    kp_1 = []
    kp_2 = []
    des_1 = []
    des_2 = []

    # 只保留掩膜中为1的特征点
    for num_c_1 in range(1, len(kp1) + 1):
        # 确保kp1[num_c_1 - 1].pt中坐标不会超出图像尺寸
        x, y = kp1[num_c_1 - 1].pt
        if 0 <= int(y) < image_mask_use_1.shape[0] and 0 <= int(x) < image_mask_use_1.shape[1]:
            if image_mask_use_1[int(y), int(x)] > 0:
                kp_1.append(kp1[num_c_1 - 1])
                des_1.append(des1[num_c_1 - 1])

    for num_c_2 in range(1, len(kp2) + 1):
        x, y = kp2[num_c_2 - 1].pt
        if 0 <= int(y) < image_mask_use_2.shape[0] and 0 <= int(x) < image_mask_use_2.shape[1]:
            if image_mask_use_2[int(y), int(x)] > 0:
                kp_2.append(kp2[num_c_2 - 1])
                des_2.append(des2[num_c_2 - 1])

    # 将特征描述符传递到GPU
    des_1 = cv2.cuda_GpuMat(np.array(des_1, np.uint8))
    des_2 = cv2.cuda_GpuMat(np.array(des_2, np.uint8))

    # 绘制关键点
    image_match_1 = cv2.drawKeypoints(image_match_1, kp_1, image_match_1, color=(0, 0, 255))
    image_match_2 = cv2.drawKeypoints(image_match_2, kp_2, image_match_2, color=(0, 0, 255))

    # 创建描述符匹配器
    bf = cv2.cuda.DescriptorMatcher_createBFMatcher(cv2.NORM_HAMMING)
    matches = bf.knnMatch(des_1, des_2, k=2)

    # 过滤匹配点
    matchesMask = [[0, 0] for i in range(len(matches))]
    good = []
    good_1 = []

    if len(matches) > 2:
        for m, n in matches:
            if m.distance < 0.75 * n.distance:
                good.append([m])
                good_1.append(m)

    # 绘制匹配结果
    matched_image = cv2.drawMatches(image_match_1, kp_1, image_match_2, kp_2, good_1, None,
                                    flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)

    pt1 = []
    pt2 = []
    for matche in good_1:
        pt1.append(kp_1[matche.queryIdx].pt)
        pt2.append(kp_2[matche.trainIdx].pt)

    # 记录匹配点的坐标
    for point1, point2 in zip(pt1, pt2):
        X_s.append(point1[0])
        Y_s.append(point1[1])
        X_f.append(point2[0])
        Y_f.append(point2[1])

    return X_s, Y_s, X_f, Y_f


# 基于GPU加速下的A-KAZE算法


def MODIS_AKAZE_Matching(MD09_1, MD09_2, MD29_1, MD29_2, n_octave, n_octavelayers):

    ice_data_1 = gdal.Open(MD29_1)

    ice_data_2 = gdal.Open(MD29_2)

    dataset_1 = gdal.Open(MD09_1)

    dataset_2 = gdal.Open(MD09_2)

    # gdal模块读取MODIS海冰范围和反射率文件

    geo_1 = dataset_1.GetGeoTransform()

    geo_2 = dataset_2.GetGeoTransform()

    geo_i_1 = ice_data_1.GetGeoTransform()

    geo_i_2 = ice_data_2.GetGeoTransform()


    # 读取仿射变换信息

    dx_1 = int((geo_i_1[0] - geo_1[0]) / geo_1[1])

    dy_1 = int((geo_i_1[3] - geo_1[3]) / geo_1[5])

    dx_2 = int((geo_i_2[0] - geo_2[0]) / geo_2[1])

    dy_2 = int((geo_i_2[3] - geo_2[3]) / geo_2[5])

    dx = (geo_2[0] - geo_1[0]) / (-500)

    dy = (geo_2[3] - geo_1[3]) / 500

    # 计算影像间地理偏移量

    image_1 = tiffread(MD09_1)

    image_2 = tiffread(MD09_2)

    image_i_1 = TIFF.imread(MD29_1)

    image_i_2 = TIFF.imread(MD29_2)

    # 影像读取

    image_i_1 = image_i_1.astype(np.uint8)

    image_i_2 = image_i_2.astype(np.uint8)

    # 影像格式转换

    image_1_test = tiffread(MD09_1)

    image_2_test = tiffread(MD09_2)

    image_i_use_1 = np.zeros(shape=(image_1_test.shape[0], image_1_test.shape[1]))

    image_i_use_2 = np.zeros(shape=(image_2_test.shape[0], image_2_test.shape[1]))

    print(f"image_i_use_1.shape: {image_i_use_1.shape}")
    print(f"dx_1: {dx_1}, dy_1: {dy_1}")
    print(f"image_i_1.shape: {image_i_1.shape}")

    image_i_use_1[dy_1:dy_1 + image_i_1.shape[0], dx_1:dx_1 + image_i_1.shape[1]] = image_i_1

    image_i_use_2[dy_2:dy_2 + image_i_2.shape[0], dx_2:dx_2 + image_i_2.shape[1]] = image_i_2
    #
    print('successful')

    # MOD29与MOD09配准

    # 陆地与非冰区域掩膜处理

    image_1 = image_equalist_cloud(image_1, image_1_test)

    image_2 = image_equalist_cloud(image_2, image_2_test)

    image1_1 = image_1.astype(np.uint8)

    image2_1 = image_2.astype(np.uint8)

    # 直方图均衡化

    kernel_lap_1_1 = np.array([[-1, -1, -1], [-1, 8, -1], [-1, -1, -1]], np.float32)

    kernel_lap_1_2 = np.array([[1, 1, 1], [1, -8, 1], [1, 1, 1]], np.float32)

    image1_lap_p = cv2.filter2D(image1_1, -1, kernel=kernel_lap_1_1)

    image2_lap_p = cv2.filter2D(image2_1, -1, kernel=kernel_lap_1_1)

    image1_lap_n = cv2.filter2D(image1_1, -1, kernel=kernel_lap_1_2)

    image2_lap_n = cv2.filter2D(image2_1, -1, kernel=kernel_lap_1_2)

    image1_lap_1 = image1_1 + image1_lap_p

    image2_lap_1 = image2_1 + image2_lap_p

    # 拉普拉斯影像构建

    X_s_1_s, Y_s_1_s, X_f_1_s, Y_f_1_s = image_matching_cloud(image1_1, image2_1, MD29_1, MD29_2, n_octave, n_octavelayers)

    X_s_2_s, Y_s_2_s, X_f_2_s, Y_f_2_s = image_matching_cloud(image1_lap_1, image2_lap_1, MD29_1, MD29_2, n_octave, n_octavelayers)

    X_s_3_s, Y_s_3_s, X_f_3_s, Y_f_3_s = image_matching_cloud(image1_lap_p, image2_lap_p, MD29_1, MD29_2, n_octave, n_octavelayers)
    #
    X_s_4_s, Y_s_4_s, X_f_4_s, Y_f_4_s = image_matching_cloud(image1_lap_n, image2_lap_n, MD29_1, MD29_2, n_octave, n_octavelayers)

    # 影像匹配


    X_s_re_1 = X_s_1_s
    Y_s_re_1 = Y_s_1_s
    X_f_re_1 = [x - dx for x in X_f_1_s]
    Y_f_re_1 = [y - dy for y in Y_f_1_s]
    U_re_1 = [x2 - x1 for x1, x2 in zip(X_s_re_1, X_f_re_1)]
    V_re_1 = [y1 - y2 for y1, y2 in zip(Y_s_re_1, Y_f_re_1)]

    X_s_1 = []
    Y_s_1 = []
    X_f_1 = []
    Y_f_1 = []

    for num_1 in range(1, len(U_re_1) + 1):

        if 1 < math.sqrt(U_re_1[num_1 - 1] * U_re_1[num_1 - 1] + V_re_1[num_1 - 1] * V_re_1[num_1 - 1]) < 80:

            X_s_1.append(X_s_re_1[num_1 - 1])
            Y_s_1.append(Y_s_re_1[num_1 - 1])
            X_f_1.append(X_f_re_1[num_1 - 1])
            Y_f_1.append(Y_f_re_1[num_1 - 1])

    # 海冰漂移量约束，这里设置为80个网格（20 km）   欧氏距离  80*0.25

    X_s_re_2 = X_s_2_s
    Y_s_re_2 = Y_s_2_s
    X_f_re_2 = [x - dx for x in X_f_2_s]
    Y_f_re_2 = [y - dy for y in Y_f_2_s]
    U_re_2 = [x2 - x1 for x1, x2 in zip(X_s_re_2, X_f_re_2)]
    V_re_2 = [y1 - y2 for y1, y2 in zip(Y_s_re_2, Y_f_re_2)]

    X_s_2 = []
    Y_s_2 = []
    X_f_2 = []
    Y_f_2 = []

    for num_2 in range(1, len(U_re_2) + 1):

        if 1 < math.sqrt(U_re_2[num_2 - 1] * U_re_2[num_2 - 1] + V_re_2[num_2 - 1] * V_re_2[num_2 - 1]) < 80:
            X_s_2.append(X_s_re_2[num_2 - 1])
            Y_s_2.append(Y_s_re_2[num_2 - 1])
            X_f_2.append(X_f_re_2[num_2 - 1])
            Y_f_2.append(Y_f_re_2[num_2 - 1])

    X_s_re_3 = X_s_3_s
    Y_s_re_3 = Y_s_3_s
    X_f_re_3 = [x - dx for x in X_f_3_s]
    Y_f_re_3 = [y - dy for y in Y_f_3_s]
    U_re_3 = [x2 - x1 for x1, x2 in zip(X_s_re_3, X_f_re_3)]
    V_re_3 = [y1 - y2 for y1, y2 in zip(Y_s_re_3, Y_f_re_3)]

    X_s_3 = []
    Y_s_3 = []
    X_f_3 = []
    Y_f_3 = []

    for num_3 in range(1, len(U_re_3) + 1):

        if 1 < math.sqrt(U_re_3[num_3 - 1] * U_re_3[num_3 - 1] + V_re_3[num_3 - 1] * V_re_3[num_3 - 1]) < 80:
            X_s_3.append(X_s_re_3[num_3 - 1])
            Y_s_3.append(Y_s_re_3[num_3 - 1])
            X_f_3.append(X_f_re_3[num_3 - 1])
            Y_f_3.append(Y_f_re_3[num_3 - 1])
    #
    X_s_re_4 = X_s_4_s
    Y_s_re_4 = Y_s_4_s
    X_f_re_4 = [x - dx for x in X_f_4_s]
    Y_f_re_4 = [y - dy for y in Y_f_4_s]
    U_re_4 = [x2 - x1 for x1, x2 in zip(X_s_re_4, X_f_re_4)]
    V_re_4 = [y1 - y2 for y1, y2 in zip(Y_s_re_4, Y_f_re_4)]

    X_s_4 = []
    Y_s_4 = []
    X_f_4 = []
    Y_f_4 = []

    for num_4 in range(1, len(U_re_4) + 1):

        if 1 < math.sqrt(U_re_4[num_4 - 1] * U_re_4[num_4 - 1] + V_re_4[num_4 - 1] * V_re_4[num_4 - 1]) < 80:
            X_s_4.append(X_s_re_4[num_4 - 1])
            Y_s_4.append(Y_s_re_4[num_4 - 1])
            X_f_4.append(X_f_re_4[num_4 - 1])
            Y_f_4.append(Y_f_re_4[num_4 - 1])

    X_s_a = []

    Y_s_a = []

    X_f_a = []

    Y_f_a = []

    X_s_b = []

    Y_s_b = []

    X_f_b = []

    Y_f_b = []

    X_s_c = []

    Y_s_c = []

    X_f_c = []

    Y_f_c = []

    for n_1 in range(1, len(X_s_1)+1):

        flag_1 = 0

        for m_1 in range(1, len(X_s_2)+1):

            if abs(X_s_1[n_1-1]-X_s_2[m_1-1]) < 0.5 and abs(Y_s_1[n_1-1]-Y_s_2[m_1-1]) < 0.5:

                flag_1 = 1

        if flag_1 == 0:

            X_s_a.append(X_s_1[n_1 - 1])
            Y_s_a.append(Y_s_1[n_1 - 1])
            X_f_a.append(X_f_1[n_1 - 1])
            Y_f_a.append(Y_f_1[n_1 - 1])

    X_s_a = X_s_a + X_s_2
    Y_s_a = Y_s_a + Y_s_2
    X_f_a = X_f_a + X_f_2
    Y_f_a = Y_f_a + Y_f_2

    for n_2 in range(1, len(X_s_a) + 1):

        flag_2 = 0

        for m_2 in range(1, len(X_s_3) + 1):

            if abs(X_s_a[n_2 - 1] - X_s_3[m_2 - 1]) < 0.5 and abs(Y_s_a[n_2 - 1] - Y_s_3[m_2 - 1]) < 0.5:

                flag_2 = 1

        if flag_2 == 0:

            X_s_b.append(X_s_a[n_2 - 1])
            Y_s_b.append(Y_s_a[n_2 - 1])
            X_f_b.append(X_f_a[n_2 - 1])
            Y_f_b.append(Y_f_a[n_2 - 1])

    X_s_b = X_s_b + X_s_3
    Y_s_b = Y_s_b + Y_s_3
    X_f_b = X_f_b + X_f_3
    Y_f_b = Y_f_b + Y_f_3

    for n_3 in range(1, len(X_s_b) + 1):

        flag_3 = 0

        for m_3 in range(1, len(X_s_4) + 1):

            if abs(X_s_b[n_3 - 1] - X_s_4[m_3 - 1]) < 0.5 and abs(Y_s_b[n_3 - 1] - Y_s_4[m_3 - 1]) < 0.5:

                flag_3 = 1

        if flag_3 == 0:

            X_s_c.append(X_s_b[n_3 - 1])
            Y_s_c.append(Y_s_b[n_3 - 1])
            X_f_c.append(X_f_b[n_3 - 1])
            Y_f_c.append(Y_f_b[n_3 - 1])

    X_s = X_s_c + X_s_4
    Y_s = Y_s_c + Y_s_4
    X_f = X_f_c + X_f_4
    Y_f = Y_f_c + Y_f_4
    # # 合并
    X_s_re = X_s
    Y_s_re = Y_s
    X_f_re = X_f
    Y_f_re = Y_f


    U_re = [x2 - x1 for x1, x2 in zip(X_s_re, X_f_re)]
    V_re = [y1 - y2 for y1, y2 in zip(Y_s_re, Y_f_re)]
    U = U_re
    V = V_re

    return X_s_re, Y_s_re, U, V, X_f_re, Y_f_re

    # 返回匹配矢量信息为，图上起点，图上终点，图上位移（U，V）



# 计算连通域的质心
def calculate_centroid(contour):
    M = cv2.moments(contour)
    if M["m00"] != 0:
        cx = int(M["m10"] / M["m00"])
        cy = int(M["m01"] / M["m00"])
    else:
        cx, cy = 0, 0
    return cx, cy

# 提取连通域并计算质心
def extract_and_compute_centroids(mask_image):
    # 提取连通域的轮廓
    contours, _ = cv2.findContours(mask_image, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    centroids = []
    for contour in contours:
        # 计算每个连通域的质心
        cx, cy = calculate_centroid(contour)
        centroids.append((cx, cy))
    return contours, centroids
def is_point_in_contour(point, contour):
    # 使用 pointPolygonTest 来判断点是否在连通域内
    # 返回值 > 0 表示点在轮廓内，返回值 == 0 表示点在轮廓上，返回值 < 0 表示点在轮廓外
    result = cv2.pointPolygonTest(contour, point, False)
    return result >= 0


# 计算每个连通域与其他连通域的匹配对数量
def calculate_match_pairs(X_s_re, Y_s_re, X_f_re, Y_f_re, centroids_1, centroids_2, contours_1, contours_2):
    match_pairs = {i: {j: [] for j in range(len(centroids_2))} for i in range(len(centroids_1))}

    # 计算连通域之间的匹配对数量，确保是相同的匹配点
    for x_s, y_s, x_f, y_f in zip(X_s_re, Y_s_re, X_f_re, Y_f_re):
        region_s = find_region((x_s, y_s), contours_1)  # 传入 contours_1
        region_f = find_region((x_f, y_f), contours_2)  # 传入 contours_2

        if region_s is not None and region_f is not None:
            # 记录匹配点对
            match_pairs[region_s][region_f].append((x_s, y_s, x_f, y_f))

    return match_pairs


# 寻找特征点所属连通域
def find_region(point, contours):
    for idx, contour in enumerate(contours):
        if is_point_in_contour(point, contour):
            # print(f"Point {point} is inside contour {idx}")
            return idx  # 返回连通域索引
    return None

# 找出匹配对数量最多的两个连通域
def find_max_match_pairs(match_pairs):
    max_matches = {}
    for region_s, pairs in match_pairs.items():
        # 过滤出有效匹配对（至少有一个匹配）
        valid_pairs = [(region_f, matches) for region_f, matches in pairs.items() if len(matches) > 0]

        if valid_pairs:
            # 找到匹配对数量最多的连通域
            max_pair = max(valid_pairs, key=lambda x: len(x[1]))
            max_matches[region_s] = max_pair  # 保存为 (region_f, matches)
    return max_matches


# 连接同一块海冰的质心
def connect_centroids_by_matches(max_matches, centroids_1, centroids_2):
    connections = []
    for region_s, (region_f, matches) in max_matches.items():  # 解包为 region_f 和匹配点列表
        connections.append((centroids_1[region_s], centroids_2[region_f]))
    return connections


# 可视化连接的质心
# def plot_centroid_connections(image1, image2, centroids_1, centroids_2, connections):
#     combined_image = np.hstack((image1, image2))
#     plt.imshow(combined_image, cmap='gray')
#
#     for (cx1, cy1), (cx2, cy2) in connections:
#         cx2_adjusted = cx2 + image1.shape[1]  # 调整第二张图像的质心位置
#         plt.plot([cx1, cx2_adjusted], [cy1, cy2], color='green', linewidth=2)
#         plt.scatter(cx1, cy1, color='red', s=50)
#         plt.scatter(cx2_adjusted, cy2, color='blue', s=50)
#
#     plt.axis('off')
#     plt.title("Connections Between Ice Floe Centroids")
#     plt.show()

def compute_orientations(contours):
    """
    计算每个轮廓的主轴方向（相对于Polar Stereographic北方向）。
    返回弧度值列表，与contours一一对应。
    """
    orientations = []
    for cnt in contours:
        if len(cnt) >= 5:  # 至少需要5个点拟合椭圆
            _, (MA, ma), angle_deg = cv2.fitEllipse(cnt)
            theta = np.deg2rad(angle_deg)       # 转弧度
            phi = theta - np.pi/2               # 转换为北方向基准
            phi = (phi + np.pi/2) % np.pi - np.pi/2  # 归一化
            orientations.append(phi)
        else:
            orientations.append(float('nan'))   # 无法拟合时返回NaN
    return orientations


def save_fig_no_border(output_path, dpi=1000):
    ax = plt.gca()
    plt.axis('off')
    for spine in ax.spines.values(): spine.set_visible(False)
    plt.savefig(
        output_path,
        dpi=dpi,
        bbox_inches='tight',
        pad_inches=0,
        transparent=False
    )

# 影像匹配主函数


path_1 = r"E:\ZhangRui\paper_1_3\data\test_6\250m_b1b2\2023195_b1b2_gray.tif"
path_2 = r"E:\ZhangRui\paper_1_3\data\test_6\250m_b1b2\2023196_b1b2_gray.tif"
path_i_1 = r"E:\ZhangRui\paper_1_3\result_matlab\test_6\250m_b1b2\2023195\2023195_250m_b1b2_binary.tif"
path_i_2 = r"E:\ZhangRui\paper_1_3\result_matlab\test_6\250m_b1b2\2023196\2023196_250m_b1b2_binary.tif"

dataset = gdal.Open(r"E:\ZhangRui\paper_1_3\data\test_6\250m_b1b2\2023195_b1b2_gray.tif")
data = dataset.ReadAsArray()

# 提取连通域的质心
mask_1 = read_image_as_numpy(path_i_1, is_mask=True)
mask_2 = read_image_as_numpy(path_i_2, is_mask=True)

centroids_1 = extract_and_compute_centroids(mask_1)
centroids_2 = extract_and_compute_centroids(mask_2)



for n_o in range(4, 5):

    for n_l in range(11, 12):

        #用于调整A-KAZE算子参数的循环

        begin_time = time.perf_counter()


        X_s_re, Y_s_re, U, V, X_f_re, Y_f_re = MODIS_AKAZE_Matching(path_1, path_2, path_i_1, path_i_2, n_o, n_l)

        end_time = time.perf_counter()


        run_time = end_time - begin_time

        print(run_time)

        # plt.imshow(data, cmap='gray')
        # plt.axis('off')
        # plt.quiver(X_s_re, Y_s_re, U, V, color='r', units='x', width=2, headwidth=5, scale=1)
        # # 红色箭头 units箭头向量单位 width箭头宽度 headwidth箭头头部宽度 scale箭头长度缩放因子
        # plt.savefig(r'E:\ZhangRui\paper_1_3\results_drift\test_2\b1\image_output_py39.png', dpi=1000)
        plt.figure()
        plt.imshow(data, cmap='gray')
        plt.quiver(X_s_re, Y_s_re, U, V, color='r', units='x', width=2, headwidth=5, scale=1)
        save_fig_no_border(r'E:\ZhangRui\paper_1_3\results_drift\test_6\b1b2\image_output_py39.png', dpi=1000)
        plt.close()

        # 输出消耗时间
        contours_1, centroids_1 = extract_and_compute_centroids(mask_1)  # 图像1的连通域和质心
        contours_2, centroids_2 = extract_and_compute_centroids(mask_2)  # 图像2的连通域和质心
        # Step 1: 计算连通域匹配对数量

        match_pairs = calculate_match_pairs(X_s_re, Y_s_re, X_f_re, Y_f_re, centroids_1, centroids_2, contours_1, contours_2)
        # Step 2: 找出匹配对数量最多的连通域对
        max_matches = find_max_match_pairs(match_pairs)

        # Step 3: 根据匹配对结果连接质心
        connections = connect_centroids_by_matches(max_matches, centroids_1, centroids_2)
        # Step 4: 可视化连接结果
        # 加载两天的影像数据
        image1 = read_image_as_numpy(path_1)
        image2 = read_image_as_numpy(path_2)
        # 可视化质心连接
        # plot_centroid_connections(image1, image2, centroids_1, centroids_2, connections)

        vectors = []
        for (x1, y1), (x2, y2) in connections:
             U = x2 - x1
             V = y1 - y2
             vectors.append((U, V))

        # 起始点的列表
        x1_vals = [x1 for (x1, y1), (x2, y2) in connections]
        y1_vals = [y1 for (x1, y1), (x2, y2) in connections]

        # 矢量的U和V
        U_vals = [U for (U, V) in vectors]
        V_vals = [V for (U, V) in vectors]
        # plt.imshow(data, cmap='gray')
        # plt.axis('off')
        # plt.quiver(x1_vals, y1_vals, U_vals, V_vals, color='r', units='x', width=2, headwidth=5, scale=1)
        # plt.savefig(r'E:\ZhangRui\paper_1_3\results_drift\test_2\b1\image_match.png', dpi=1000)
        # plt.show()
        plt.figure()
        plt.imshow(data, cmap='gray')
        plt.quiver(x1_vals, y1_vals, U_vals, V_vals, color='r',units='x', width=2, headwidth=5, scale=1)
        save_fig_no_border(r'E:\ZhangRui\paper_1_3\results_drift\test_6\b1b2\image_match_2.png', dpi=1000)
        plt.close()




        # 加载两天的影像数据（保持原样）
        image1 = read_image_as_numpy(path_1)
        image2 = read_image_as_numpy(path_2)

        # 创建画布
        plt.figure(figsize=(15, 10))

        # 显示第一天的影像（灰度）
        plt.imshow(image1, cmap='gray')

        # --- 修改部分：仅绘制匹配的第二天轮廓 ---
        # 提取匹配的第二天连通域索引
        matched_regions_f = {region_f for region_s, (region_f, _) in max_matches.items()}

        # 绘制第二天海冰轮廓（仅匹配的）
        contours_2, _ = cv2.findContours(mask_2, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for idx, contour in enumerate(contours_2):
            if idx in matched_regions_f:
                plt.plot(contour[:, 0, 0], contour[:, 0, 1], 'b-', linewidth=3)

        # 绘制漂移矢量（红色箭头）
        plt.quiver(x1_vals, y1_vals, U_vals, V_vals,
                   color='r', units='xy', scale=1, width=2,
                   headwidth=5, headlength=4)

        # 不需要图例和标题
        # plt.legend(loc='upper right')  # 移除图例
        # plt.title("Sea Ice Drift Tracking with Matched Contours", fontsize=14)  # 移除标题

        # 不需要坐标轴
        plt.axis('off')

        # 保存结果
        save_fig_no_border(r'E:\ZhangRui\paper_1_3\results_drift\test_6\b1b2\ice_drift_matched_contours.png', dpi=300)
        plt.close()

        # 在主流程中，提取 contours 和 centroids 后，插入：
        contours_1, centroids_1 = extract_and_compute_centroids(mask_1)
        contours_2, centroids_2 = extract_and_compute_centroids(mask_2)

        # 计算两天各自的主轴方向列表（单位：弧度）
        orientations_1 = compute_orientations(contours_1)
        orientations_2 = compute_orientations(contours_2)

        # 在得到最大匹配对 max_matches 后，计算每块浮冰的旋转角度变化：
        rotation_results = []  # 存储 (region_idx_day1, region_idx_day2, ori1, ori2, delta_ori)

        for region_s, (region_f, matches) in max_matches.items():
            ori1 = orientations_1[region_s]
            ori2 = orientations_2[region_f]
            if not (math.isnan(ori1) or math.isnan(ori2)):
                # 计算 delta，归一化到 [-π/2, π/2]
                delta = ori2 - ori1
                delta = (delta + np.pi / 2) % np.pi - np.pi / 2
                rotation_results.append((region_s, region_f, ori1, ori2, delta))

        # 最后可以把结果保存为 CSV：
        import pandas as pd

        df_rot = pd.DataFrame(rotation_results,
                              columns=['region_day1', 'region_day2', 'orientation_day1_rad',
                                       'orientation_day2_rad', 'delta_orientation_rad'])
        #编号，orientation主轴方向，delta_orientation_rad两天之间的旋转角度变化
        df_rot.to_csv(r'E:\ZhangRui\paper_1_3\results_drift\test_6\b1b2\floe_rotation_angles.csv', index=False)
        print("已保存各浮冰块的旋转角度变化到 floe_rotation_angles.csv")



        # 获取第一个输入图像的投影和地理变换信息
        dataset = gdal.Open(path_1)
        geotransform = dataset.GetGeoTransform()
        projection = dataset.GetProjection()


        # 创建坐标转换函数
        def pixel2world(geotransform, x, y):
            """将像素坐标转换为地理坐标（米）"""
            x_geo = geotransform[0] + x * geotransform[1] + y * geotransform[2]
            y_geo = geotransform[3] + x * geotransform[4] + y * geotransform[5]
            return x_geo, y_geo


        # 转换所有匹配点到地理坐标
        X1_geo = []
        Y1_geo = []
        X2_geo = []
        Y2_geo = []
        U_geo = []  # 这些将是地理距离（米）
        V_geo = []  # 这些将是地理距离（米）

        for x, y, u, v in zip(x1_vals, y1_vals, U_vals, V_vals):
            # 转换起点坐标
            x_start, y_start = pixel2world(geotransform, x, y)

            # 转换终点坐标（起点+位移）
            x_end, y_end = pixel2world(geotransform, x + u, y - v)

            # 计算地理位移（米）
            u_geo = x_end - x_start
            v_geo = y_start - y_end  # 注意y轴方向相反

            X1_geo.append(x_start)
            Y1_geo.append(y_start)
            X2_geo.append(x_end)
            Y2_geo.append(y_end)
            U_geo.append(u_geo)
            V_geo.append(v_geo)

        # 现在X_geo, Y_geo是Polar Stereographic WGS1984坐标（米）
        # U_geo, V_geo是地理位移分量（米）


        # 如果需要保存结果到文件
        results = pd.DataFrame({
            'X1_geo': X1_geo,
            'Y1_geo': Y1_geo,
            'X2_geo': X2_geo,
            'Y2_geo': Y2_geo,
        })

        output_csv = r'E:\ZhangRui\paper_1_3\results_drift\test_6\b1b2\drift_vectors_geo.csv'
        results.to_csv(output_csv, index=False)
        print(f"\n结果已保存到: {output_csv}")


