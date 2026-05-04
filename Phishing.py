import pandas as pd
pd.set_option("display.max_columns" , None)
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split 
from sklearn.preprocessing import MinMaxScaler
#matplotlib inline 
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset,DataLoader


dataframe=pd.read_csv("dataset_phishing.csv")
# print(dataframe)
# print(dataframe.shape)

# print(dataframe.head(10))

dataframedataframe=dataframe.drop(["url"] , axis=1 , inplace=True) # inplace = true indicate modifying data frame directly.
# print(dataframe.head())

object_features=[col for col in dataframe.columns if dataframe[col].dtype=="O"]
# print(object_features)
# print(dataframe['status'].value_counts())

# with plt.style.context(style="bmh"):
#      fig=dataframe['status'].value_counts().plot.bar(figsize=(6,5), fontsize=15 , title="Analyzing status feature using bar"
#                                                      , xlabel='class label'
#                                                      , ylabel='No.of records '
#                                                      )
# plt.show()

class_labels=dataframe['status'].unique().tolist()
class_labels.sort()
# print(class_labels)

# For mapping each unique label in the status to a numeric value using a dictionry.  
class_dict={}
for idx,label in enumerate(class_labels):
    class_dict[label]=idx
# print(class_dict)


# Replaces the class labels in status with their numeric mappings from class_dict
dataframe['status']=dataframe['status'].map(class_dict)
# print(dataframe.head()) 

# X -> All features of data except status(Target)
# Y -> Status featues has been droped.

X=dataframe.iloc[:,:-1]
Y=dataframe.iloc[:,-1:]
# print(X.head())
# print(Y.head())

# Normalize data in range 0 to 1 to be all features has equal effect in training 
Scaler = MinMaxScaler() # x-min(x) / max(x) - min(x).
Scaler.fit(X.values) # To calc min and max for each feature col in x 

x_Scaled = Scaler.transform(X.values) # use calcuted min and max from fit to scale each value in the dataset 
# print(x_Scaled)

# To convert x_scaled to data frame 
new_X = pd.DataFrame(data=x_Scaled , columns = X.columns)

# Split X to train and test && split Y to train and test && test size = 0.2 of rows = 0.2*11430 = testing data 
# random_state to each time running the program the colums are fixed has any vlaue let say =1 this meaning not change seclected data in each time , fix running of the program not any any time run this program , a new out put will be returned 
# shuffle = true to randomize the order of the samples before splitting the data into training and testing subsets.
# stratify as when choose y train has 25% of 0 and 75% of 1 and the same in the y test this meaning to split all (1) in test for example and all (0) in the train 
# in this model y is splited into 50% and 50%
# stratify fix the problem that when choising train and test randomly -> trainn will take all 1 and test take all 0 ,, so stratify avoid this problem

x_train , x_test , y_train , y_test = train_test_split(
    new_X , Y , test_size=0.2 , random_state=1 , shuffle=True , stratify=Y
)   

# print(x_train.head())
# print(x_test.head())
# print(y_train.head())
# print(y_test.head())


# Tensor like multi dim. -> Tensor add additional dim . form [1,2] to [[1] , [2]] as deep learning reqiure that 
# Torch transform from numpy to tensor 
train_input_tensor = torch.from_numpy(x_train.values).float() # .float(): Ensures tensors have a floating-point data type.
train_label_tensor = torch.from_numpy(y_train['status'].values).float()
test_input_tensor = torch.from_numpy(x_test.values).float()
test_label_tensor = torch.from_numpy(y_test['status'].values).float()

# print(test_input_tensor)
# print(train_label_tensor)
# print(test_input_tensor)
# print(test_label_tensor)

#unsqueeze add new dimision take parameter = 1 for train and test 
# Adds an extra dimension to the target tensors (from shape [batch_size] to [batch_size, 1]), as neural networks often expect targets to have the same shape as their output 
# for train
train_label_tensor2 = train_label_tensor.unsqueeze(1)
#for test 
val_label_tensor2 = test_label_tensor.unsqueeze(1)

# After create tensors , collect them in data set 
# create data set for train 
train_dataset = TensorDataset(train_input_tensor , train_label_tensor2)
 # create data set for test 
val_dataset = TensorDataset(test_input_tensor , val_label_tensor2)

# Omanmtation -> increase data set to increase training 

#data set has =  Sample ( single feature -> Each column ) , patch (divide data sets into batches or samples  or collection to be trained ) , epoch ( after ending batches or all data set  and we can have more than one epoch (can train it again) )
# Contain dataset into data loader with batch size = 32 

train_loader = DataLoader(dataset=train_dataset , batch_size= 32 , shuffle=True)
val_loader = DataLoader(dataset=val_dataset , batch_size= 32 , shuffle=True)


# print(len(train_loader))
# print(len(train_dataset))
# print(len(val_loder))
# print(len(val_dataset))

# ensures your code can dynamically choose the best available hardware for computation
# Cuda which is much faster for parallel operations required in deep learning.
# CPU ensuring compatibility across devices.
#determine computing device cuda or cpu
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# print(device)

# Module super class 
class MLP (nn.Module):
    def __init__(self , dropout = 0.4) : #constructor for initialize layers of the model. droupout used in regulariayion 40% for prevent overfitting 
     super (MLP , self).__init__() # call super constructor 
     self.network = nn.Sequential(  #Defines the neural network layers and their order using nn.Sequential that contain all layers
        nn.Linear(in_features=87 , out_features= 300), # linear represent fully connected layer = fist layer.
        nn.ReLU(), #Activation function determine impact of each feature in the output. max(0,x)
        nn.BatchNorm1d(num_features=300), # to compute mean and stsndard deviatiion for nirmalize output of out features 
        nn.Dropout(p=dropout),

        nn.Linear(in_features=300 , out_features= 100), # 2nd layer ( Hidden layer )
        nn.ReLU(),
        nn.BatchNorm1d(num_features=100),

        nn.Linear(in_features=100 , out_features=1), # 3rd layer (output layer )
        nn.Sigmoid() # Activation fn maps output for range between 0 and 1 used in classification 
      )
    def forward (self , x): #  prediction from input to output ->Data Flow start with input feature then applying neural network layers to return x (Final output or prediction) 
     x=self.network(x) # applying neural network layers
     return x 

model =MLP(droupout = 0.4)
print(model)
#############################################################################################

# optmization in training only 
#batch --> 32 sample, after i finish all batches then i finished one epoch

# Use Adam Optimiation to minimize loss function using learining rate = 0.001 that identify how fast model learns
# Used for optimazation to get optimal solution (update parameters (wighets & bais) to minimize loss function)
optimizer=torch.optim.Adam(params=model.parameters(),lr=0.001) 

# Binary Cross-Entropy Loss (BCELoss) for binary classification.
criterion=nn.BCELoss() 

def train_loop(model,train_loader,val_loader,device,optimizer,criterion,batch_size,epochs):
    model=model.to(device)
    train_batch_size=len(train_loader)
    val_batch_size=len(val_loader)

    # Collect all metrics used to evaluate model
    history={"train_accuracy":[], "train_loss":[], "val_accuracy":[],"val_loss":[]}

    for epoch in range(epochs): 
        model.train()
        train_accuracy=0
        train_loss=0
        val_accuracy=0
        val_loss=0

        for X,y in train_loader:
            X=X.to(device) # move input tensor to h/w dvive which is GPU in case ot cuda or CPU 
            y=y.to(device)

            #Forward 
            outputs=model(X) 
            pred=torch.round(outputs)

            #loss 
            loss=criterion(outputs,y) 

            #Backward_propagation
            optimizer.zero_grad() # remove gradient lines which split 0 from 1 before computing grdient of the current batch
            loss.backward() # compute gredient of the loss function and optimizer use them to update parametrs 
            optimizer.step() #update wieghts using computed gredient

            cur_train_loss=loss.item()
            # compare prediction with actual label produce true if correct pred , .sum() Count no. of true , .item() convert sum from pyTorch to integer
            # divide count of correct pred over batch size to compute accuracy.
            cur_train_accuracy=(pred==y).sum().item()/batch_size 
            train_accuracy+=cur_train_accuracy
            train_loss+=cur_train_loss

        model.eval()

        with torch.no_grad():
            for X,y in val_loader:
                X=X.to(device)
                y=y.to(device)

                outputs=model(X)
                pred=torch.round(outputs)

                loss=criterion(outputs,y)

                cur_val_loss=loss.item()
                cur_val_accuracy=(pred==y).sum().item()/batch_size

                val_accuracy+=cur_val_accuracy
                val_loss+=cur_val_loss
                
        train_accuracy=train_accuracy/train_batch_size
        train_loss=train_loss/train_batch_size

        val_accuracy=val_accuracy/val_batch_size
        val_loss=val_loss/val_batch_size
        
        print(f"[{epoch+1:>3d}/{epochs:>3d}],train_accuracy:{train_accuracy:>5f},train_loss{train_loss:>5f},val_accuracy:{val_accuracy:>5f},val_loss:{val_loss:>5f}")
        history['train_accuracy'].append(train_accuracy)
        history['train_loss'].append(train_loss)
        history['val_accuracy'].append(val_accuracy)
        history['val_loss'].append(val_loss)

    PATH="trained_model.pt"
    torch.save(model.state_dict(),PATH)
    return history

history=train_loop(model,train_loader,val_loader,device,optimizer,criterion,batch_size=32,epochs=100)
