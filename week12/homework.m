clearvars
close all
clc

txt = fileread('call_wild.txt');
txt = lower(txt);
txt = regexprep(txt,'(?<=chapter ).?.?.?','');
txt = regexprep(txt, '[''—-]', '');
txt = regexprep(txt, '[^a-z]+', ' ');
words = split(strtrim(txt),' ');

[p_hat,a_hat] = Markov(words);

nexttile
bar(string(('a':'z').').',p_hat)
xlabel('Letter')
ylabel('$\hat \pi_i$',Interpreter='latex')
title('Initial probabilities')

nexttile
heatmap(a_hat,XData=string(('a':'z').').',YData=string(('a':'z').').')
xlabel('Next letter j')
ylabel('Current letter i')
title('a_{ij}')

function [p_hat,a_hat] = Markov(words)
k = 26;
p = zeros(k,1);
a = zeros(k,k);

for i = 1:length(words)
    idx = double(words{i}) - double('a') + 1;
    p(idx(1)) = p(idx(1)) + 1;

    for j = 1:length(idx)-1
        a(idx(j), idx(j+1)) = a(idx(j), idx(j+1))+1;
    end
end


p_hat = p/sum(p);
a_hat = a./sum(a,2);
end