clearvars
close all
clc

T = readtable('t116.csv');

p1 = sum(ismember(T.action, 'reads'))/size(T,1);
p2 = sum(ismember(T.action, 'skips'))/size(T,1);

S = entropy(p1,p2);

known_size = sum(ismember(T.author,'known'));
unknown_size = sum(ismember(T.author,'unknown'));

p11 = sum(ismember(T.author, 'known') & ismember(T.action, 'reads')) / known_size;
p12 = sum(ismember(T.author, 'known') & ismember(T.action, 'skips')) / known_size;

p21 = sum(ismember(T.author, 'unknown') & ismember(T.action, 'reads')) / unknown_size;
p22 = sum(ismember(T.author, 'unknown') & ismember(T.action, 'skips')) / unknown_size;

m_i = [-known_size/size(T,1)*entropy(p11,p12);
    -unknown_size/size(T,1)*entropy(p21,p22)];

ig_author = S+sum(m_i)

new_size = sum(ismember(T.thread,'new'));
follow_size = sum(ismember(T.thread,'follow_up'));

p11 = sum(ismember(T.thread, 'new') & ismember(T.action, 'reads')) / new_size;
p12 = sum(ismember(T.thread , 'new') & ismember(T.action, 'skips')) / new_size;

p21 = sum(ismember(T.thread, 'follow_up') & ismember(T.action, 'reads')) / follow_size;
p22 = sum(ismember(T.thread, 'follow_up') & ismember(T.action, 'skips')) / follow_size;

m_i = [-new_size/size(T,1)*entropy(p11,p12);
    -follow_size/size(T,1)*entropy(p21,p22)];

ig_thread = S+sum(m_i)

long_size = sum(ismember(T.length,'long'));
short_size = sum(ismember(T.length,'short'));

p11 = sum(ismember(T.length, 'long') & ismember(T.action, 'reads')) / long_size;
p12 = sum(ismember(T.length , 'long') & ismember(T.action, 'skips')) / long_size;

p21 = sum(ismember(T.length, 'short') & ismember(T.action, 'reads')) / short_size;
p22 = sum(ismember(T.length, 'short') & ismember(T.action, 'skips')) / short_size;

m_i = [-long_size/size(T,1)*entropy(p11,p12);
    -short_size/size(T,1)*entropy(p21,p22)];

ig_length = S+sum(m_i)

function S = entropy(p1,p2)
if p1 == 0 && p2 == 0
    S = 0;
elseif p1 == 0
    S = -p2*log2(p2);
elseif p2 == 0
    S = -p1*log2(p1);
else
    S = -p1*log2(p1)-p2*log2(p2);
end
end