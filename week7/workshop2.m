%% Initialisation
clearvars
close all
clc

rng('default'); % if reproducibility of results is needed

% Data onboarding
% Load the data
load("test_data.mat")
testdata = X';
testclass = y;

load('train_data.mat')
traindata = X';
trainclass = y;

% Data standardisation
% Mean variance normalisation
t1_avg = mean(traindata(:,1));
t2_avg = mean(traindata(:,2));
t3_avg = mean(traindata(:,3));

t1_std = std(traindata(:,1));
t2_std = std(traindata(:,2));
t3_std = std(traindata(:,3));

normalised_traindata = [(traindata(:,1)-t1_avg) /t1_std, (traindata(:,2)-t2_avg)/t2_std, (traindata(:,3)-t3_avg)/t3_std];
normalised_testdata = [(testdata(:,1)-t1_avg) /t1_std, (testdata(:,2)-t2_avg)/t2_std, (testdata(:,3)-t3_avg)/t3_std];

traindata = normalised_traindata;
testdata = normalised_testdata;

mean_f = mean(traindata)

std_f = std(traindata)

% Find out how the data oriented and determine the sizes
[row_train, column_train] = size(traindata)

[row_test, column_test] = size(testdata)

data_balance = [sum(trainclass==1), sum(trainclass==2), sum(trainclass==3)]

% Visualise the data
hold on
for i = 1:length(trainclass)
    if trainclass(i) == 1
        plot3(traindata(i,1),traindata(i,2),traindata(i,3),'bo')
    elseif trainclass(i) == 2
        plot3(traindata(i,1),traindata(i,2),traindata(i,3),'ro')
    else
        plot3(traindata(i,1),traindata(i,2),traindata(i,3),'ko')
    end
end

for i = 1:length(testclass)
    if testclass(i) == 1
        plot3(testdata(i,1),testdata(i,2),testdata(i,3),'b*')
    elseif testclass(i) == 2
        plot3(testdata(i,1),testdata(i,2),testdata(i,3),'r*')
    else
        plot3(testdata(i,1),testdata(i,2),testdata(i,3),'k*')
    end
end
xlabel('Feature 1')
ylabel('Feature 2')
zlabel('Feature 3')
grid on
view(3)


% Optional: Feature selection if necessary

% Classifier design
% Study the the data and the complexity of the multi-class classification problem


% Implement two supervised classification models that are reasonable for solving the problem

% Classifier training
% Decision tree
dt = fitctree(traindata,trainclass);

% Optional: optimise the classifiers' hyperparameters with appropriate data


% Classify the test set samples using the models
dt_pred = predict(dt,testdata);
rt_pred = mode(random_forest(traindata,trainclass,testdata,11),2);
knn_pred = knn(trainclass,traindata,testdata,3);
gaus_pred = gaussian_classifier(traindata, trainclass, testdata);

% Performance evaluation: compare the classification performances of the models
dt_acc = sum(dt_pred==testclass)/length(testclass)
rt_acc = sum(rt_pred==testclass)/length(testclass)
knn_acc = sum(knn_pred==testclass)/length(testclass)
gaus_acc = sum(gaus_pred==testclass)/length(testclass)

% Check generalisation
dt_pred_train = predict(dt,traindata); 
rt_pred_train = mode(random_forest(traindata,trainclass,traindata,11),2);
knn_pred_train = knn(trainclass,traindata,traindata,3);
gaus_pred_train = gaussian_classifier(traindata, trainclass, traindata);

dt_train = sum(dt_pred_train==trainclass)/length(trainclass)
rt_train = sum(rt_pred_train==trainclass)/length(trainclass)
knn_train = sum(knn_pred_train==trainclass)/length(trainclass)
gaus_train  = sum(gaus_pred_train==trainclass)/length(trainclass)

dt_conf = confusion_m(testclass,dt_pred);
rt_conf = confusion_m(testclass,rt_pred);
knn_conf = confusion_m(testclass,knn_pred);
gaus_conf = confusion_m(testclass,gaus_pred);


% class-wise accuracy
dt_class = diag(dt_conf)./sum(dt_conf,2)
rt_class = diag(rt_conf)./sum(rt_conf,2)
knn_class = diag(knn_conf)./sum(knn_conf,2)
gaus_class = diag(gaus_conf)./sum(gaus_conf,2)


figure
nexttile()
heatmap(dt_conf,XLabel='Predicted', YLabel='True')
title('Confusion matrix of decision tree')

nexttile()
heatmap(rt_conf,XLabel='Predicted', YLabel='True')
title('Confusion matrix of random forest classifier')

nexttile()
heatmap(knn_conf,XLabel='Predicted', YLabel='True')
title('Confusion matrix of knn classifier')

nexttile()
heatmap(gaus_conf,XLabel='Predicted', YLabel='True')
title('Confusion matrix of statistical classifier')

function M = confusion_m(testclass, pred)
p11 = zeros(size(testclass));
p12 = zeros(size(testclass));
p13 = zeros(size(testclass));

p21 = zeros(size(testclass));
p22 = zeros(size(testclass));
p23 = zeros(size(testclass));

p31 = zeros(size(testclass));
p32 = zeros(size(testclass));
p33 = zeros(size(testclass));

for i = 1:length(testclass)
    p11(i) = (pred(i) == 1) && (testclass(i)==1);
    p12(i) = (pred(i) == 1) && (testclass(i)==2);
    p13(i) = (pred(i) == 1) && (testclass(i)==3);

    p21(i) = (pred(i) == 2) && (testclass(i)==1);
    p22(i) = (pred(i) == 2) && (testclass(i)==2);
    p23(i) = (pred(i) == 2) && (testclass(i)==3);

    p31(i) = (pred(i) == 3) && (testclass(i)==1);
    p32(i) = (pred(i) == 3) && (testclass(i)==2);
    p33(i) = (pred(i) == 3) && (testclass(i)==3);
end

M = [sum(p11), sum(p21), sum(p31);
    sum(p12), sum(p22), sum(p32);
    sum(p13), sum(p23), sum(p33)];
end

function predictions = random_forest(traindata,trainclass, testdata, trees)
[row_train, ~] = size(traindata);
[row_test, ~] = size(testdata);

predictions = zeros([row_test, trees]);

for i = 1:trees
    idx = randi([1,row_train],[row_train,1]);
    rt = fitctree(traindata(idx,:),trainclass(idx));
    predictions(:,i) = predict(rt,testdata);
end

end

function testclass = knn(trainclass,traindata, testdata,k)
testclass = zeros([length(testdata),1]);

for i = 1:length(testdata)
    pred_label = 0;
    test_sample = testdata(i,:);
    distances = zeros(size(trainclass));

    for j = 1:length(traindata)
        distances(j) = sqrt(sum((test_sample-traindata(j,:)).^2));
    end

    [~,index] = mink(distances,k);
    label_1 = sum(trainclass(index)==1);
    label_2 = sum(trainclass(index)==2);
    label_3 = sum(trainclass(index)==3);

    if label_1==label_2 || label_2==label_3 || label_1==label_3
         label_1 = sum(trainclass(index(1:end-1))==1);
         label_2 = sum(trainclass(index(1:end-1))==2);
         label_3 = sum(trainclass(index(1:end-1))==3);
         if max([label_1, label_2, label_3])==label_1
             pred_label = 1;
         elseif max([label_1, label_2, label_3])==label_2
             pred_label = 2;
         elseif max([label_1, label_2, label_3])==label_3
             pred_label = 3;
         end
    elseif max([label_1, label_2, label_3])==label_1
        pred_label = 1;
    elseif max([label_1, label_2, label_3])==label_2
        pred_label = 2;
    elseif max([label_1, label_2, label_3])==label_3
        pred_label = 3;
    end
    testclass(i) = pred_label;
end
end

function gaus_pred = gaussian_classifier(traindata, trainclass, testdata)
t1 = traindata(trainclass==1,:);
t2 = traindata(trainclass==2,:);
t3 = traindata(trainclass==3,:);


mu = [mean(t1); mean(t2); mean(t3)];

sig1 = cov(t1);
sig2 = cov(t2);
sig3 = cov(t3);

pr = [sum(trainclass==1)/length(trainclass), sum(trainclass==2)/length(trainclass), sum(trainclass==3)/length(trainclass)];

g = zeros(size(testdata));

W1 = -1/2*inv(sig1);
W2 = -1/2*inv(sig2);
W3 = -1/2*inv(sig3);

w1 = inv(sig1)*mu(1,:)';
w2 = inv(sig2)*mu(2,:)';
w3 = inv(sig3)*mu(3,:)';

w01 = -1/2*mu(1,:)*inv(sig1)*mu(1,:)' - 1/2*log(det(sig1)) + log(pr(1));
w02 = -1/2*mu(2,:)*inv(sig2)*mu(2,:)' - 1/2*log(det(sig2)) + log(pr(2));
w03 = -1/2*mu(3,:)*inv(sig3)*mu(3,:)' - 1/2*log(det(sig3)) + log(pr(3));


g(:,1) = sum((testdata*W1).*testdata,2) + testdata*w1 + w01;
g(:,2) = sum((testdata*W2).*testdata,2) + testdata*w2 + w02;
g(:,3) = sum((testdata*W3).*testdata,2) + testdata*w3 + w03;

[~,gaus_pred] = max(g,[],2);
end