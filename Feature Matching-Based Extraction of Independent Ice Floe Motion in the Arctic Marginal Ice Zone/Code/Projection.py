import rasterio
from rasterio.transform import from_bounds
from PIL import Image
import numpy as np
import os

# 配置CUDA和OpenCV动态链接库路径
os.add_dll_directory(r'D:\Program Files\CUDA_manage\CUDA12.1\CUDA02\bin')
os.add_dll_directory(r'D:\Program Files\opencv_contrib_cuda_4.8.0.20230804_win_amd64\x64\vc17\bin')
import cv2

# 读取 GeoTIFF 文件
with rasterio.open(r"E:\ZhangRui\paper_1_3\data\test_6\250m_b1b2\2023195_b1b2_gray.tif") as geotiff:
    geotiff_bounds = geotiff.bounds
    geotiff_crs = geotiff.crs
    geotiff_transform = geotiff.transform
    geotiff_res = geotiff.res
    geotiff_data = geotiff.read(1)  # 读取第一个波段数据


# 读取 PNG 图像并转换为 NumPy 数组
png_image = Image.open(r"E:\ZhangRui\paper_1_3\result_matlab\test_6\250m_b1b2\2023195\2023195_b1b2_grayerode_2020139_cropped.png")
png_data = np.array(png_image)


# 检查图像的通道数，如果是灰度图像则添加一个维度
if len(png_data.shape) == 2:
    # 如果是灰度图像，添加一个通道维度  -
    png_data = np.expand_dims(png_data, axis=-1)

# 获取 PNG 图像的尺寸（包括通道数）
png_height, png_width, _ = png_data.shape  # 现在保证有三个维度


# 生成新的仿射变换，将 PNG 图像对齐到 GeoTIFF 范围
new_transform = from_bounds(
    *geotiff_bounds,
    width=png_width,
    height=png_height
)

# 使用 OpenCV 进行仿射变换
src_points = np.float32([[0, 0], [0, png_height], [png_width, png_height]])
dst_points = np.float32([
    [0, 0],
    [0, geotiff_data.shape[0]],
    [geotiff_data.shape[1], geotiff_data.shape[0]]
])
affine_matrix = cv2.getAffineTransform(src_points, dst_points)
registered_png = cv2.warpAffine(png_data, affine_matrix, (geotiff_data.shape[1], geotiff_data.shape[0]))

# 定义固定保存路径
output_dir = r'E:\ZhangRui\paper_1_3\result_matlab\test_6\250m_b1b2\2023195'
if not os.path.exists(output_dir):
    os.makedirs(output_dir)  # 如果路径不存在，则创建

# 配准后的 RGB 图像保存路径
registered_png_path = os.path.join(output_dir, "2023195_250m_b1b2_peizhun.tif")

# 保存配准后的 RGB 图像
registered_meta = geotiff.meta.copy()
registered_meta.update({
    "width": registered_png.shape[1],
    "height": registered_png.shape[0],
    "transform": new_transform,
    "crs": geotiff_crs,
    "count": 3,  # RGB 图像有 3 个通道
    "dtype": 'uint8'
})
with rasterio.open(registered_png_path, "w", **registered_meta) as dest:
    for i in range(3):  # 写入每个通道
        dest.write(registered_png[..., i], i + 1)

print(f"配准后的 RGB 图像已保存至：{registered_png_path}")

# 将非黑色像素设置为 1，黑色像素设置为 0
binary_raster_image = np.where(
    (registered_png == [0, 0, 0]).all(axis=-1),
    0,  # 黑色像素设为 0
    1   # 非黑色像素设为 1
).astype(np.uint8)  # 转换为 8 位无符号整型

# 二值化栅格影像保存路径
binary_output_path = os.path.join(output_dir, "2023195_250m_b1b2_binary.tif")

# 保存二值化影像为 GeoTIFF
new_meta = geotiff.meta.copy()
new_meta.update({
    "width": binary_raster_image.shape[1],
    "height": binary_raster_image.shape[0],
    "transform": new_transform,
    "crs": geotiff_crs,
    "count": 1,  # 单波段
    "dtype": 'uint8'  # 数据类型设置为 uint8
})
with rasterio.open(binary_output_path, "w", **new_meta) as dest:
    dest.write(binary_raster_image, 1)  # 写入第一个波段

print(f"二值栅格影像已保存至：{binary_output_path}")
print("PNG shape:", png_data.shape)
print("Registered PNG shape:", registered_png.shape)

