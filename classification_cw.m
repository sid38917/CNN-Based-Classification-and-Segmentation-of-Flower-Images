sourceDir   = fullfile(pwd,'17flowers');                
preparedDir = fullfile(pwd,'17flowers_preprocessed');
inputSize   = [256 256 3];
trainRatio  = 0.70;
valRatio    = 0.15;
testRatio   = 0.15;

% Creating preprocessed folder
if ~exist(preparedDir,'dir')
    mkdir(preparedDir);
    for c = 1:17
        % create folder for different classes
        dstFolder = fullfile(preparedDir,sprintf('class%02d',c));
        mkdir(dstFolder);
        startIdx = (c-1)*80 + 1;
        for idx = startIdx:(startIdx+79)
            % naming convention for each image 
            src = fullfile(sourceDir,sprintf('image_%04d.jpg',idx));
            if ~exist(src,'file')
                src = fullfile(sourceDir,sprintf('%d.jpg',idx));
            end
            % if image exists copy it to the class folder
            if exist(src,'file')
                copyfile(src, fullfile(dstFolder,sprintf('%04d.jpg',idx)));
            end
        end
    end
end

% reads all images, looks in the subfolder, uses folder name as label
imds = imageDatastore(preparedDir,'IncludeSubfolders',true,'LabelSource','foldernames');

% randomly split into train/test/val
[imdsTrain, rest] = splitEachLabel(imds, trainRatio, 'randomize');
[imdsVal,   imdsTest] = splitEachLabel(rest, valRatio/(valRatio+testRatio), 'randomize');
% data augmentation
augmenter = imageDataAugmenter('RandRotation',[-25 25],'RandXTranslation',[-30 30],'RandYTranslation',[-30 30],'RandXReflection',true);

% apply augmentations to all training data, and resize the input to 256x256x3
augTrain = augmentedImageDatastore(inputSize, imdsTrain, 'DataAugmentation', augmenter);
augVal   = augmentedImageDatastore(inputSize, imdsVal);
augTest  = augmentedImageDatastore(inputSize, imdsTest);

% class weights
tbl = countEachLabel(imdsTrain);
classWeights = median(tbl.Count)./tbl.Count;

% cnn layers
numClasses = numel(categories(imdsTrain.Labels));
layers = [
    imageInputLayer(inputSize,'Normalization','zscore','Name','input')
    
    % block 1
    convolution2dLayer(3,32,'Padding','same','WeightsInitializer','he','Name','conv1_1')
    batchNormalizationLayer('Name','bn1_1')
    reluLayer('Name','relu1_1')
    convolution2dLayer(3,32,'Padding','same','WeightsInitializer','he','Name','conv1_2')
    batchNormalizationLayer('Name','bn1_2')
    reluLayer('Name','relu1_2')
    maxPooling2dLayer(2,'Stride',2,'Name','pool1')
    
    % block 2 - more filters, deeper features, and dropout
    convolution2dLayer(3,64,'Padding','same','WeightsInitializer','he','Name','conv2_1')
    batchNormalizationLayer('Name','bn2_1')
    reluLayer('Name','relu2_1')
    convolution2dLayer(3,64,'Padding','same','WeightsInitializer','he','Name','conv2_2')
    batchNormalizationLayer('Name','bn2_2')
    reluLayer('Name','relu2_2')
    maxPooling2dLayer(2,'Stride',2,'Name','pool2')
    dropoutLayer(0.25,'Name','drop2')
 
    % block 3 - high level features, dropout
    convolution2dLayer(3,128,'Padding','same','WeightsInitializer','he','Name','conv3_1')
    batchNormalizationLayer('Name','bn3_1')
    reluLayer('Name','relu3_1')
    convolution2dLayer(3,128,'Padding','same','WeightsInitializer','he','Name','conv3_2')
    batchNormalizationLayer('Name','bn3_2')
    reluLayer('Name','relu3_2')
    maxPooling2dLayer(2,'Stride',2,'Name','pool3')
    dropoutLayer(0.30,'Name','drop3')


    % classifier layer
    fullyConnectedLayer(256,'WeightsInitializer','he','Name','fc1')
    batchNormalizationLayer('Name','bn_fc1')
    reluLayer('Name','relu_fc1')
    dropoutLayer(0.50,'Name','drop_fc1')
    
    fullyConnectedLayer(numClasses,'Name','fc_out')
    softmaxLayer('Name','softmax')
    classificationLayer('Name','classOutput','Classes',tbl.Label,'ClassWeights',classWeights )
];

% delete(gcp('nocreate'))

% parpool("local")  
% training options
options = trainingOptions('adam', ...
    'InitialLearnRate',1e-3, ...
    'LearnRateSchedule','piecewise', ...
    'LearnRateDropFactor',0.5, ...
    'LearnRateDropPeriod',5, ...
    'L2Regularization',1e-4, ...
    'MaxEpochs',8, ...
    'MiniBatchSize',64, ...
    'Shuffle','every-epoch', ...
    'ValidationData',augVal, ...
    'ValidationFrequency',floor(numel(imdsTrain.Files)/32), ...
    'Plots','training-progress', ...
    'Verbose',true, ...
    'ExecutionEnvironment','cpu');

% train network 
tStart = tic;
net = trainNetwork(augTrain, layers, options);
tTotal = toc(tStart)/60;

% evaluate on validation set
YPredVal  = classify(net, augVal);
valAcc    = mean(YPredVal == imdsVal.Labels)*100;
YPredTest = classify(net, augTest);
testAcc   = mean(YPredTest == imdsTest.Labels)*100;

fprintf('Validation Accuracy: %.2f%%\n', valAcc);
fprintf('    Test Accuracy: %.2f%%\n\n', testAcc);

% confusion matrix 
figure;
confusionchart(imdsTest.Labels, YPredTest);
title('Test Confusion Matrix');

save('classification_model.mat','net');
