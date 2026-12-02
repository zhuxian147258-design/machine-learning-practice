import pandas as pd #数据预处理的库
import os #处理操作系统。     python标准库，和操作系统打交道。
import re
filePaths=[]#保存文件的路径
fileContents=[]#保存文件路径对应的内容
for root,dirs,files in  os.walk(r"/机器学习/DBSCAN/chapters"):#0s,WaLk是真接文件夹进遍历 #os.l1stdirO遍历分卷中的所有文件
    for name in files:
        filePath = os.path.join(root, name)      #root+'\\'+name获取每个卷文件的路径
        filePaths.append(filePath)      #卷文件路径添加到列表fiePaths中
        f = open(filePath,'r',encoding='utf-8')
        next(f)
        fileContent = f.read()#读取每一卷中的文件内容
        f.close()
        fileContents.append(fileContent)  #将每一卷的文件内容添加到列表fieContents
corpos = pd.DataFrame({      #将文件路径及文件内容添加为DataFrame框架中
     "filePaths":filePaths,  #int() str() float('3.142')
    "fileContent":fileContents})      #训练大家的数据处理能力
print(corpos)
import jieba #保存的词库就是辞海    形容词、语气词 不会作为核心关键词的。提前我就剔除TF-IDF的计算
jieba.load_userdict(r"C:\Users\27096\PycharmProjects\PythonProject\机器学习\DBSCAN\红楼梦\红楼梦词库.txt")#导入分词库，把红楼梦专属的单词添加到jieba词库中。
corpos['cutWords'] = corpos['fileContent'].apply(jieba.lcut)

print(corpos['cutWords'].head())