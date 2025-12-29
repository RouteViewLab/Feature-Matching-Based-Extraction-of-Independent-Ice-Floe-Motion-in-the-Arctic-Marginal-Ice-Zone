clf;

tstart = tic; % 计时脚本执行时间
imPath = 'E:\ZhangRui\paper_1_3\data\test_6\250m_b1b2\'; % 设置图像文件路径
imName = '2023195_b1b2_gray.tif'; % 设置图像文件名
baseName = imName(1:end-4); % 提取去除扩展名后的基础图像名称

writePath = 'E:\ZhangRui\paper_1_3\result_matlab\test_6\250m_b1b2\2023195\'; % 设置保存结果的路径
cd(imPath) % 切换到图像文件夹
im = imread(imName); % 读取图像


rows = size(im,1); % 获取图像的行数
cols = size(im,2); % 获取图像的列数

impad = padarray(im,[1 1],0,'both'); % 对图像进行填充，边缘增加0值
clear im 
rowspad = size(impad,1); % 填充后的行数
colspad = size(impad,2); % 填充后的列数

imshow(impad) % 显示填充后的图像
title('Image','FontSize',20) % 设置标题

im_1 = impad == 1; % 找到图像中值为1的像素
imshow(im_1) % 显示值为1的像素
title('Pixel Values of 1 (White)','FontSize',20) % 设置标题
clear im_1 % 清除临时变量

pixval1out = 0; % 控制是否去除值为1的像素
if pixval1out == 1  
    impad(impad==1) = 0; % 如果pixval1out为1，则将所有值为1的像素改为0
end

borderInds = ~impad; % 获取图像边缘的像素索引

imInds = ~borderInds; % 获取非边缘区域的像素
seb = strel('disk',1); % 创建一个半径为1的圆形结构元素
imIndse1 = imerode(imInds,seb); % 腐蚀操作
imIndse2 = imerode(imIndse1,seb); % 再次腐蚀操作
borderStripInds = logical(imInds-imIndse2); % 计算腐蚀前后的差异，得到边缘带区域
clear borderInds imInds seb imIndse1 imIndse2

imshow(borderStripInds) % 显示边缘带区域
title('Image Border','FontSize',20)

imGray = mat2gray(impad); % 将图像转换为灰度图像

imhist(imGray); % 显示灰度图像的直方图
h = gca;
h.FontSize = 14; % 设置坐标轴字体大小
ha = get(gcf,'children');
set(ha(1),'fontsize',14); % 设置直方图标签字体大小
title('Image Histogram','FontSize',18)

bwt = 0.35;
bwpad = imbinarize(imGray,bwt);
imshow(bwpad)
 title('Binary Image','FontSize',18)

imshow(bwpad) % 显示二值化图像
title('Binary Image','FontSize',18)

bw = bwpad(2:end-1,2:end-1); % 去掉图像的边缘区域
imwrite(bw, [writePath,baseName,'_otsu',strrep(num2str(bwt),'.',''),'_classified.tif']) % 保存二值化图像
fprintf('Image Saved')

maxNumErosions =3; % 最大腐蚀次数

fprintf('Eroding Image to Test Number of Erosions...\n');
seRadius = 1; % 设置腐蚀结构元素的半径
se = strel('disk',seRadius); % 创建一个腐蚀结构元素

bwetest = bwpad; % 保存当前二值化图像
for i = 1:maxNumErosions
    bwetest1 = bwetest; 
    bwetest = imerode(bwetest1,se); % 执行腐蚀操作
end
clear bwetest1

bwetest = imfill(bwetest,'holes'); % 填充腐蚀后的图像中的孔洞

Letest = bwlabel(bwetest); % 给图像中的连通区域标签
Letestrgb = label2rgb(Letest,'jet','w','shuffle'); % 将标签转换为RGB图像

imshow(Letestrgb) % 显示标记后的图像
title('Labeled Eroded Floes','FontSize',18)
clear bwetest Letest Letestrgb;

m = maxNumErosions;
i = 0;
numErosions = double.empty;
while m >= 1
    i = i + 1;
    if m == 1
       numErosions(i) = 1;
       numErosions(i+1) = 0;
       break
    end
    numErosions(i) = m;
    m = floor(m/2);
end
clear m

numf = 0; 
L = zeros([rowspad colspad]); 
bwfilt = bwpad;

for i = 1:length(numErosions)   
    bwe = bwfilt; 
    erosionTag = zeros([rowspad colspad]);

    if numErosions(i) >= 1               
        for n = 1:numErosions(i)
            formatSpec = 'Hierarchical Step %g, Floe Erosion %g\n';
            fprintf(formatSpec,i,n)
            
            bwe1 = bwe;
            bwe = imerode(bwe1,se); % 执行腐蚀操作
            erosionTag(logical(bwe1-bwe)) = n; % 标记腐蚀的像素
        end
        clear bwe1
        formatSpec = 'Hierachical Step %g, Filling Holes in Floes\n';
        fprintf(formatSpec,i)

        bwe = imfill(bwe,'holes'); % 填充腐蚀后图像中的孔洞        

        formatSpec = 'Hierachical Step %g, Labeling Floes\n';
        fprintf(formatSpec,i)
        
        [Le,nume] = bwlabel(bwe); % 对二值化图像进行连通区域标记

        Lr = Le; 
        clear Le;
        
        bwr = zeros([rowspad colspad]); 
        expansionTag = bwe;
        clear bwe
        
        for n = 1:numErosions(i)
            tExpandStart = tic;
            formatSpec = 'Hierachical Step %g, Floe Expansion %g\n';
            fprintf(formatSpec,i,n)
            
            Lr(~Lr) = NaN;    
            erosionStep = -n+numErosions(i)+1;
            Lr(erosionTag==erosionStep) = NaN;  
            regrowing = true;
            expit = 0;  
            
            while regrowing == true
                expit = expit + 1;                
                nanI = isnan(Lr);                
                tic
                LrMode = modefilt(Lr); % 执行modefilt滤波
                toc
                Lr(erosionTag==erosionStep) = LrMode(erosionTag==erosionStep);
                nanF = isnan(Lr);        
                nanDiff = abs(nanI-nanF);
                regrowing = any(nanDiff,'all');        
            end
            
            formatSpec = '%g expansion iterations at this step';
            fprintf(formatSpec,expit)
            tExpandEnd = toc(tExpandStart);              
            bwr(~isnan(Lr)) = 1;            
            expansionTag = expansionTag + (erosionTag==erosionStep);
            expansionTag(expansionTag>0) = 1;    
            
            unlabeledFloes = expansionTag - bwr;             
            [Lu,numu] = bwlabel(unlabeledFloes);
            Lu(Lu>0) = nume + 1;           
            Lr(isnan(Lr)) = 0;
            Lr = Lr + Lu;  
        end    
        clear LrMode expansionTag erosionTag Lu nanI nanF nanDiff bwr unlabeledFloes;

    else
        fprintf('Final Hierarchical Step, No Erosions')
        [Le,nume] = bwlabel(bwfilt); % 如果没有进行腐蚀，直接进行标记
        Lr = Le;
        clear bwe erosionTag Le
    end

    if i == length(numErosions)
        fprintf('Final Hierarchical Step, Segmenting and Filtering Final Labeled Floes')
    else 
        formatSpec = 'Hierarchical Step %g, Segmenting and Filtering Labeled Floes Only';
        fprintf(formatSpec,i);
    end

    bwfilt(Lr<=nume) = 0; % 过滤标记后的二值图像
    
    Lr(Lr>nume) = 0;
    Lr(Lr>0) = Lr(Lr>0) + numf; 
    L = L + Lr;
         
    if i == length(numErosions)
        fprintf('Saving Final Segmented Image');
    else
        formatSpec = 'Hierarchical Step %g, Saving Current Segmented Image';
        fprintf(formatSpec,i);
    end
    
    Lrgb = label2rgb(L(2:end-1,2:end-1),'jet','k','shuffle'); % 将标记结果转换为RGB图像
    wLrgb = whos('Lrgb');
    
    imshow(Lrgb) % 显示RGB图像
    title('Segmented Sea Ice Floes (RGB)','FontSize',18)
    
    Lpause = L;
    L = L(2:end-1,2:end-1);
    numfmax = max(Lpause,[],'all');
    save([[writePath,baseName,'_otsu',strrep(num2str(bwt),'.',''),'e',num2str(maxNumErosions),'hs'],'_labeled.mat'],'rows','cols','bwt','bw','numErosions','L','Lrgb','numfmax','-v7.3')
    L = Lpause;
    clear Lpause
    
    if wLrgb.bytes < 2^32-1
        imwrite(Lrgb,[[writePath,baseName,'_otsu',strrep(num2str(bwt),'.',''),'e',num2str(maxNumErosions),'hs'],'_labeled_rgb.png']);
    else
        imwrite(Lrgb(1:floor((end)/2),1:end,:),[[writePath,baseName,'_otsu',strrep(num2str(otsuThresh),'.',''),'e',num2str(maxNumErosions),'hs'],'_labeled_rgb_1.png']);
        imwrite(Lrgb(floor((end)/2)+1:end-1,1:end,:),[[writePath,baseName,'_otsu',strrep(num2str(otsuThresh),'.',''),'e',num2str(maxNumErosions),'hs'],'_labeled_rgb_2.png']);
    end
    

    numf = max(L,[],'all');
end
clear Lr

bwfiltAny = any(bwfilt,'all');

Lbc = L;


% 统计每块海冰的面积（像素数量）
stats = regionprops(L, 'Area'); % 计算每块区域的面积
numRegions = numel(stats); % 获取区域总数

% 输出每块海冰的面积
fprintf('共检测到 %d 块海冰。\n', numRegions);
for i = 1:numRegions
    fprintf('海冰块 %d: 面积 = %d 像素\n', i, stats(i).Area);
end

% 如果需要将所有面积存储到数组中
areas = [stats.Area]; % 提取所有区域的面积到一个数组


figure;
bar(areas);
xlabel('海冰块编号');
ylabel('面积（像素数）');
title('每块海冰的面积统计');


% 设定最小面积阈值
minAreaThreshold = 80; 

% 统计连通区域面积
stats = regionprops(L, 'Area'); % 获取每块区域的面积
areas = [stats.Area];          % 将面积提取为数组

% 保留满足面积条件的区域索引
% 保留满足面积条件的区域索引
validRegions = find(areas >= minAreaThreshold);

% 创建一个新的标记图，仅保留有效区域（保留原始编号）
L_filtered = L; % 复制原始标记矩阵
L_filtered(~ismember(L, validRegions)) = 0; % 将不符合条件的区域设为背景

% 将过滤后的标记矩阵直接转换为 RGB 图像（保留原编号）
Lrgb_filtered = label2rgb(L_filtered, 'jet', 'k', 'shuffle');
Lrgb_cropped = Lrgb_filtered(2:end-1, 2:end-1, :); % 去掉上下左右边界

% 保存结果
imwrite(Lrgb_cropped, [writePath, baseName, '_filtered_labeled_rgb_resized.png']);
save([writePath, baseName, '_filtered_labeled_resized.mat'], 'L_filtered', 'areas', 'minAreaThreshold', '-v7.3');

fprintf('所有结果均已调整为原始图像的尺寸并保存。\n');

fprintf('面积大于 %d 像素的海冰块数量: %d\n', minAreaThreshold, numel(validRegions));

fprintf('Image Segmentation Files Saved; please see accompanying readMe file for a detailed explanation of the Segmentation Files.')
tEnd = toc(tstart); % 计算并输出脚本执行的总时间


% 计算并提取经过面积过滤后海冰块的质心
stats = regionprops(L_filtered, 'Centroid', 'Area'); % 获取质心和面积

% 提取质心和面积信息
stats = regionprops(L_filtered, 'Centroid', 'Area'); % 获取质心和面积
validStats = []; % 用于存储有效的质心和面积信息
validAreas = []; % 用于存储有效的面积信息

% 过滤掉质心为 NaN 的海冰块
for i = 1:numel(stats)
    if ~any(isnan(stats(i).Centroid)) % 检查质心的每个坐标
        validStats = [validStats, stats(i)]; % 只保留有效质心的区域
        validAreas = [validAreas, stats(i).Area]; % 同时保存面积信息
    end
end

% 输出每个有效海冰块的质心
fprintf('共检测到 %d 块有效海冰，以下为每块海冰的质心坐标及面积：\n', numel(validStats));
for i = 1:numel(validStats)
    fprintf('海冰块 %d: 质心 = (%.2f, %.2f), 面积 = %d 像素\n', i, validStats(i).Centroid(1), validStats(i).Centroid(2), validAreas(i));
end

% 将质心坐标和对应的面积存储为一个表格
centroidTable = table();
centroidTable.number = (1:numel(validStats))'; % 海冰块编号
centroidTable.cp_X = arrayfun(@(x) x.Centroid(1), validStats)'; % 提取每个海冰块的 X 坐标
centroidTable.cp_Y = arrayfun(@(x) x.Centroid(2), validStats)'; % 提取每个海冰块的 Y 坐标
centroidTable.area = validAreas'; % 海冰块的面积

% 保存为 CSV 文件
writetable(centroidTable, fullfile(writePath, [baseName, '_centroids_and_areas.csv']));
fprintf('质心坐标与面积已保存至 CSV 文件。\n');



% 假设L_filtered是经过面积过滤后的标签矩阵
% 你可以使用之前的面积过滤代码来得到L_filtered

se = strel('disk', 1);  % 半径为1的圆形结构元素（可以根据需要调整）

% 创建一个新的图像来存储处理结果
L_filtered_outer_removed = L_filtered;  % 保持原标签矩阵

% 获取经过面积过滤后的连通区域信息
stats = regionprops(L_filtered, 'PixelIdxList');  % 获取每个海冰块的像素索引

% 遍历每个区域，进行腐蚀操作
for i = 1:numel(stats)
    % 获取当前过滤后的海冰块的像素索引
    currentPixels = stats(i).PixelIdxList;
    
    % 对该海冰块执行腐蚀操作
    bw_temp = false(size(L_filtered));  % 创建一个临时二值图像
    bw_temp(currentPixels) = true;  % 设置当前海冰块的像素为1
    
    % 执行腐蚀操作
    bw_temp_eroded = imerode(bw_temp, se);  % 通过腐蚀去除外面的一圈像素
    
    % 将腐蚀后的结果更新到原始标签矩阵中
    L_filtered_outer_removed(currentPixels) = bw_temp_eroded(currentPixels);  % 替换原来的区域
end

% 重新标记去除外圈像素后的图像
[L_new, num] = bwlabel(L_filtered_outer_removed > 0);  % 对腐蚀后的结果重新标记

% 将修改后的标签矩阵转换为RGB图像显示
Lrgb_filtered_outer_removed = label2rgb(L_new, 'jet', 'k', 'shuffle');  % 保持不同标签对应不同颜色

% 删除图像的上下左右4个边的像素
Lrgb_filtered_outer_removed_cropped = Lrgb_filtered_outer_removed(2:end-1, 2:end-1, :);  % 去掉上下左右的边界

imshow(Lrgb_filtered_outer_removed_cropped);
title('Sea Ice Floes After Removing Outer Pixels (Filtered and Cropped)');

% 保存裁剪后的图像
imwrite(Lrgb_filtered_outer_removed_cropped, [writePath, baseName, 'erode_2020139_cropped.png']);

% 保存结果
save([writePath, baseName, '_filtered_labeled_removed_outer_filtered_cropped.mat'], 'L_new', '-v7.3');

fprintf('结果已保存。\n');



% 获取分割图像的边界
boundaries = bwboundaries(L_filtered(2:end-1,2:end-1)); 

% 读取原图像
originalIm = imread(imName); 

% 创建一个新的图形窗口
figure;

% 显示原图像
imshow(originalIm); 
hold on; % 保持当前图像

% 设置轮廓的颜色和宽度
boundaryColor = 'r';  % 设置轮廓颜色为红色
boundaryWidth = 1;    % 设置轮廓宽度

% 绘制每一个分割块的轮廓
for k = 1:length(boundaries)
    boundary = boundaries{k};
    plot(boundary(:,2), boundary(:,1), boundaryColor, 'LineWidth', boundaryWidth); 
end

title('Sea Ice Segmentation with Boundaries','FontSize',18);
hold off;  % 释放图像

% 保存最终图像，使用saveas函数或exportgraphics
outputPath = [writePath, baseName, '_segmented_with_boundaries.png'];
saveas(gcf, outputPath);  % 保存为PNG文件
fprintf('Saved the image with boundaries at: %s\n', outputPath);