% defining folders 
imageFolder = fullfile(pwd, 'daffodilSeg', 'ImagesRsz256');
labelFolder = fullfile(pwd, 'daffodilSeg', 'LabelsRsz256');

% handle raw input images
imds = imageDatastore(imageFolder);
% primary classes
classes = ["flower","background"];
labelIDs = [1, 0]; 

% for ground truth masks and pairing images with pixel labels
pxds = pixelLabelDatastore(labelFolder, classes, labelIDs);

ds = pixelLabelImageDatastore(imds, pxds);

% shuffle all file indices, split data 80/20
numFiles  = numel(imds.Files);
idx       = randperm(numFiles);
nTrain    = round(0.8 * numFiles);
trainIdx  = idx(    1 : nTrain       );
valIdx    = idx(nTrain+1 : end        );

imdsTrain = subset(imds, trainIdx);
pxdsTrain = subset(pxds, trainIdx);
imdsVal   = subset(imds,   valIdx);
pxdsVal   = subset(pxds,   valIdx);


dsTrain = pixelLabelImageDatastore(imdsTrain, pxdsTrain, 'OutputSize',[256 256]);
dsVal   = pixelLabelImageDatastore(imdsVal,   pxdsVal,  'OutputSize',[256 256]);

% CNN 
numClasses = numel(classes);
inputSize = [256 256 3];

layers = [
    imageInputLayer(inputSize, 'Name','input')
    
    %encoder
    convolution2dLayer(3, 32, 'Padding','same','Name','conv_1')
    batchNormalizationLayer('Name','bn_1')
    reluLayer('Name','relu_1')
    maxPooling2dLayer(2,'Stride',2,'Name','maxpool_1')
    
    convolution2dLayer(3, 64, 'Padding','same','Name','conv_2')
    batchNormalizationLayer('Name','bn_2')
    reluLayer('Name','relu_2')
    maxPooling2dLayer(2,'Stride',2,'Name','maxpool_2')
   
    %decoder 
    transposedConv2dLayer(4, 64, 'Stride',2, 'Cropping','same','Name','transpConv_1')
    batchNormalizationLayer('Name','bn_3')
    reluLayer('Name','relu_3')
    
    transposedConv2dLayer(4, 32, 'Stride',2, 'Cropping','same','Name','transpConv_2')
    batchNormalizationLayer('Name','bn_4')
    reluLayer('Name','relu_4')
    
    % final pixel classification
    convolution2dLayer(1, numClasses, 'Padding','same','Name','convFinal')
    softmaxLayer('Name','softmax')
    pixelClassificationLayer('Name','pixelClassLayer')];

options = trainingOptions('sgdm', ...
    'MaxEpochs', 20, ...
    'InitialLearnRate', 1e-3, ...
    'MiniBatchSize', 4, ...
    'Shuffle','every-epoch', ...
    'Verbose', true, ...
    'ValidationData',dsVal,...
    'ValidationFrequency',10,...
    'Plots','training-progress');

% train network 
segmentnet = trainNetwork(ds, layers, options);

save('segmentation_network.mat','segmentnet');

% run on validation set
resultsDir = fullfile(pwd,'valResults');
if ~exist(resultsDir,'dir')
    mkdir(resultsDir)
end
pxdsResults = semanticseg(dsVal, segmentnet, ...
    'MiniBatchSize',4, ...
    'WriteLocation',resultsDir);

% semantic segmentation on validation
metrics = evaluateSemanticSegmentation(pxdsResults, pxdsVal, 'Verbose',false);

meanIoU = metrics.DataSetMetrics.MeanIoU;
fprintf('mean IoU on validation set: %.3f\n', meanIoU);
cm = metrics.ClassMetrics;
classNames   = cm.Properties.RowNames;
% display per class accuracy and IoU
pixelAcc     = cm.Accuracy;  
iouPerClass  = cm.IoU;

T = table(classNames, pixelAcc, iouPerClass,'VariableNames', {'Class','PixelAccuracy','IoU'});
disp(T)


% visualise a random image sample
rndIdx = randi(numel(imdsVal.Files));
Iorig  = readimage(imdsVal, rndIdx);
GTcat   = readimage(pxdsVal, rndIdx);      

Ires = imresize(Iorig, [256 256]);
GTres = imresize(GTcat,   [256 256], 'nearest');

Cpred = semanticseg(Ires, segmentnet, 'MiniBatchSize', 4);

overlayPred = labeloverlay(Ires, Cpred,     'Transparency', 0.4);
overlayGT   = labeloverlay(Ires, GTres,     'Transparency', 0.4);


figure;

subplot(2,2,1);
imshow(Ires);
title('input image');

subplot(2,2,2);
imshow(overlayGT);
title('ground truth overlay');

subplot(2,2,3);
imshow(overlayPred);
title('predicted segmentation');

subplot(2,2,4);
imshow(GTres == 'flower');
title('raw ground truth mask');