import os
# 备注：CUDA的安装路径
# 备注：opencv_contrib_cuda的安装路径
# os.add_dll_directory('C:\\Program Files\\NVIDIA GPU Computing Toolkit\\CUDA\\v12.0\\bin')

os.add_dll_directory(r'D:\Program Files\CUDA_manage\CUDA12.1\CUDA02\bin')
os.add_dll_directory(r'D:\Program Files\opencv_contrib_cuda_4.8.0.20230804_win_amd64\x64\vc17\bin')

import cv2
print(f'OpenCV: {cv2.__version__} for python installed and working')
import rasterio
import numpy as np


def rgb_to_grayscale_with_spatial_info(image_path, output_path):
    # 读取RGB图像
    with rasterio.open(image_path) as src:
        image = src.read([1, 2, 3]).astype(np.float32)  # 读取RGB三个波段
        transform = src.transform  # 获取地理变换信息
        crs = src.crs  # 获取坐标参考系统
        profile = src.profile  # 获取原始数据的元数据

    # 计算灰度图像（常用加权公式）
    gray_image = 0.2989 * image[0] + 0.5870 * image[1] + 0.1140 * image[2]
    gray_image = gray_image.astype(np.uint8)

    # 更新profile信息，使其只包含单波段
    profile.update(dtype=rasterio.uint8, count=1)

    # 保存灰度图像，并保持空间信息
    with rasterio.open(output_path, 'w', **profile) as dst:
        dst.write(gray_image, 1)

    print(f"灰度图像已保存至 {output_path}，并保持了空间信息")


input_image = r"E:\ZhangRui\paper_1_3\data\test_6\250m_b1b2\2023196_b1b2.tif"  # 输入RGB栅格图像路径
output_image = r'E:\ZhangRui\paper_1_3\data\test_6\250m_b1b2\2023196_b1b2_gray.tif'  # 输出灰度图像路径
rgb_to_grayscale_with_spatial_info(input_image, output_image)