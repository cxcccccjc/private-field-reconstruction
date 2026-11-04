import torch
import torch.nn as nn
import torch.optim as optim
import math 
import torch.nn.functional as F
import pandas as pd 
import numpy as np
from tqdm import tqdm

import copy

import pickle

import warnings
warnings.filterwarnings('ignore')

import sys
import os

current_file_path = os.path.abspath(__file__)
current_directory = os.path.dirname(current_file_path)
parent_directory = os.path.dirname(current_directory)
project_directory =  os.path.dirname(parent_directory)
                       

sys.path.insert(1,project_directory)
sys.path.insert(1,os.getcwd())


from parameter_setting import Globel_param



np.random.seed(0)

from ENV.lab_value_report import Experiment_record

def load_data(file_path):

    with open(file_path, 'rb') as file:
        data = pickle.load(file)
    return data

def save_data(instance, file_path):

    with open(file_path, 'wb') as file:
        pickle.dump(instance, file)
    print(f"The result data is saved in {file_path}")




def clones(module, N):
    return nn.ModuleList([copy.deepcopy(module) for _ in range(N)])


class Encoder(nn.Module):

    def __init__(self, layer, N):
        super(Encoder, self).__init__()
        self.layers = clones(layer, N)
        self.norm = LayerNorm(layer.size)

    def forward(self, x,scale_for_trust, mask=None):

        for layer in self.layers:
            x = layer(x,scale_for_trust, mask)
        return self.norm(x)


class LayerNorm(nn.Module):

    def __init__(self, features, eps=1e-6):
        super(LayerNorm, self).__init__()
        self.a_2 = nn.Parameter(torch.ones(features))
        self.b_2 = nn.Parameter(torch.zeros(features))
        self.eps = eps

    def forward(self, x):
        mean = x.mean(-1, keepdim=True)
        std = x.std(-1, keepdim=True)
        return self.a_2 * (x - mean) / (std + self.eps) + self.b_2



class SublayerConnection(nn.Module):


    def __init__(self, size, dropout):
        super(SublayerConnection, self).__init__()
        self.norm = LayerNorm(size)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, sublayer):

        return x + self.dropout(sublayer(self.norm(x)))


class EncoderLayer(nn.Module):


    def __init__(self, size, self_attn, feed_forward, dropout):
        super(EncoderLayer, self).__init__()
        self.self_attn = self_attn
        self.feed_forward = feed_forward
        self.sublayer = clones(SublayerConnection(size, dropout), 2)
        self.size = size

    def forward(self, x,scale_for_trust, mask=None):
        
        x = self.sublayer[0](x, lambda x: self.self_attn(x, x, x,scale_for_trust, mask))
        return self.sublayer[1](x, self.feed_forward)
    

def attention(query, key, value,scale_for_trust, mask=None, dropout=None):
   
    d_k = query.size(-1)
    scores = torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(d_k)

    if mask is not None:
        scores = scores.masked_fill(mask == 0, -1e9)
    p_attn = scores.softmax(dim=-1)
    if dropout is not None:
        p_attn = dropout(p_attn)
    return torch.matmul(p_attn, value), p_attn

class MultiHeadedAttention(nn.Module):
    def __init__(self, h, d_model, dropout=0.1):
      
        super(MultiHeadedAttention, self).__init__()
        assert d_model % h == 0
        self.d_k = d_model // h
        self.h = h
        self.linears = clones(nn.Linear(d_model, d_model), 4)
        self.attn = None
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, query, key, value,scale_for_trust, mask=None):
        
        if mask is not None:

            mask = mask.unsqueeze(1)
        nbatches = query.size(0)

        query, key, value = [
            lin(x).view(nbatches, -1, self.h, self.d_k).transpose(1, 2)
            for lin, x in zip(self.linears, (query, key, value))
        ]

        x, self.attn = attention(
            query, key, value,scale_for_trust, mask=mask, dropout=self.dropout
        )

        x = (
            x.transpose(1, 2)
            .contiguous()
            .view(nbatches, -1, self.h * self.d_k)
        )
        del query
        del key
        del value
        return self.linears[-1](x)

class PositionwiseFeedForward(nn.Module):
    

    def __init__(self, d_model, d_ff, dropout=0.1):
        super(PositionwiseFeedForward, self).__init__()
        self.w_1 = nn.Linear(d_model, d_ff)
        self.w_2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):

        return self.w_2(self.dropout(self.w_1(x)))



class PositionalEncoding(nn.Module):
   

    def __init__(self, d_model, dropout, max_len):
        super(PositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(p=dropout)


        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2) * -(math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)

        self.register_buffer("pe", pe)

    def forward(self, x):
        x = x + self.pe[1:x.size(0)+1, : ].requires_grad_(False)
        return self.dropout(x).to(device)




class EmbeddingLayer(nn.Module):
    def __init__(self, input_dim , d_model):
        super(EmbeddingLayer, self).__init__()

        self.linear = nn.Linear(input_dim, d_model)


    def forward(self, x):
    
        output = self.linear(x)
        return output
        


def get_next_divisible(n, n_heads):
    x = n if n % n_heads == 0 else ((n // n_heads) + 1) * n_heads
    if x % 2 != 0:
        x += n_heads  
    return x

class TransformerCompletionModel(nn.Module):
    def __init__(self, input_dim_T,input_dim_S, num_heads, num_layers,dropout):
        super(TransformerCompletionModel, self).__init__()
        
        #
        d_model_T  = int(parameters.d_model_coe * input_dim_T)
        d_model_S  = int(parameters.d_model_coe * input_dim_S)

        d_model_T = get_next_divisible(d_model_T,num_heads)

        d_model_S = get_next_divisible(d_model_S,num_heads)


        r_T = int(0.5 * input_dim_T)
        r_S = int(0.5 * input_dim_S)


        #value-embedding
        self.embedding_T = EmbeddingLayer(input_dim_T,d_model_T) # --》（T， d_model）
        self.embedding_S = EmbeddingLayer(input_dim_S,d_model_S) # --》（N， d_model）




        ## construct transformer
        c = copy.deepcopy
        attn_T = MultiHeadedAttention(num_heads, d_model_T, dropout)
        attn_S = MultiHeadedAttention(num_heads, d_model_S, dropout)
    
        ff_T = PositionwiseFeedForward(d_model_T, r_T, dropout)
        ff_S = PositionwiseFeedForward(d_model_S, r_S, dropout)


        self.transformer_T = Encoder(EncoderLayer(d_model_T, c(attn_T), c(ff_T), dropout), num_layers)
        self.transformer_S = Encoder(EncoderLayer(d_model_S, c(attn_S), c(ff_S), dropout), num_layers)

    

        self.fc_out_T =  nn.Linear(d_model_T,input_dim_T) 

        self.fc_out_S =  nn.Linear(d_model_S,input_dim_S) 

        self.fc_out_T_2 =  nn.Linear(d_model_T,d_model_T) 

        self.fc_out_S_2 =  nn.Linear(d_model_S,d_model_S) 

        self.fc_out_T_3 =  nn.Linear(d_model_T,input_dim_T) 

        self.fc_out_S_3 =  nn.Linear(d_model_S,input_dim_S) 

        self.fc_out_T_4 =  nn.Linear(input_dim_T,input_dim_T) 

        self.fc_out_S_4 =  nn.Linear(input_dim_S,input_dim_S) 


        self.fc_final_out = nn.Linear(2*input_dim_T,input_dim_T) 




    def forward(self, x , positional_encoding_T,positional_encoding_S,scale_for_trust):# x -> (T,N); positional_encoding -> (T,d_model)

        embedding_value_matrix_T = self.embedding_T(x) # 
        embedding_value_matrix_S = self.embedding_S(x.T) # 

        x_T = embedding_value_matrix_T +  positional_encoding_T  
        x_S = embedding_value_matrix_S +   positional_encoding_S  


        x_T = x_T.unsqueeze(0) # (T,d_model) --> (1,T,d_model)
        x_T = F.tanh(x_T) 

        x_S = x_S.unsqueeze(0) # (T,d_model) --> (1,T,d_model)
        x_S = F.tanh(x_S) 


        x_T = self.transformer_T(x_T,scale_for_trust) 

        x_T = F.tanh(x_T) 

        x_S = self.transformer_S(x_S,scale_for_trust)  
        x_S = F.tanh(x_S) 


      
        
        x_T = self.fc_out_T(x_T) 


        x_S = self.fc_out_S(x_S) 
        
        completed_data = self.fc_final_out(torch.cat((x_T, x_S.permute(0,2,1)), dim=2)) 

        return completed_data

import numpy as np 
import os




if  __name__ == '__main__':
    
    if len(sys.argv) == 7 :
        control_variable_value1 = sys.argv[3]

        if '.' in control_variable_value1:
            control_variable_value1 = float(control_variable_value1)
        else:
            control_variable_value1 = int(control_variable_value1)

        control_variable_value2 = sys.argv[4]

        if '.' in control_variable_value2:
            control_variable_value2 = float(control_variable_value2)
        else:
            control_variable_value2 = int(control_variable_value2)

        parameters = Globel_param(control_variable_value1,control_variable_value2)
        os.environ['CUDA_VISIBLE_DEVICES'] = '0,1'
        cuda_index = sys.argv[5]
        
        device = torch.device("cuda:{}".format(cuda_index) if torch.cuda.is_available() else "cpu")

    else: 
        os.environ['CUDA_VISIBLE_DEVICES'] = '0,1'
        cuda_index = sys.argv[4]

        device = torch.device("cuda:{}".format(cuda_index) if torch.cuda.is_available() else "cpu")

        control_variable_value = sys.argv[3]

        if '.' in control_variable_value:
            control_variable_value = float(control_variable_value)
        else:
            control_variable_value = int(control_variable_value)

        parameters = Globel_param(control_variable_value)


    lab_time = int(sys.argv[1])

    control_variable_name = sys.argv[2]

    
    ########################
    if len(sys.argv) == 7 :
        if sys.argv[-1][:3] == 'ubd':
            folder_name =  'basic_env/basic_data/{}/{}_default'.format(parameters.data_name,control_variable_name)         
        elif sys.argv[-1] == 'rbd_trust_level':
            folder_name =  'basic_env/basic_data/{}/{}_mean_{}_std_{}'.format(parameters.data_name,control_variable_name,control_variable_value1,control_variable_value2)
        elif sys.argv[-1] == 'rbd_dropout':
            folder_name =  'basic_env/basic_data/{}/{}_missing_ratio_{}'.format(parameters.data_name,control_variable_name,control_variable_value1)  
        elif sys.argv[-1] == 'rbd_num_heads_with_sparse_ratio':
            folder_name =  'basic_env/basic_data/{}/{}_missing_ratio_{}'.format(parameters.data_name,control_variable_name,control_variable_value1)  
        elif sys.argv[-1] == 'rbd_num_heads_with_slot_number':
            folder_name =  'basic_env/basic_data/{}/{}_slot_number_{}'.format(parameters.data_name,control_variable_name,control_variable_value1)  
        elif sys.argv[-1] == 'rbd_emb_dim_with_sparse_ratio':
            folder_name =  'basic_env/basic_data/{}/{}_missing_ratio_{}'.format(parameters.data_name,control_variable_name,control_variable_value1)  
        elif sys.argv[-1] == 'rbd_emb_dim_with_slot_number':
            folder_name =  'basic_env/basic_data/{}/{}_slot_number_{}'.format(parameters.data_name,control_variable_name,control_variable_value1)  
        elif sys.argv[-1] == 'rbd_con_thre':
            folder_name =  'basic_env/basic_data/{}/{}_{}'.format(parameters.data_name,control_variable_name,control_variable_value1)  


    else:
        if sys.argv[-1][:3] == 'ubd':
            folder_name =  'basic_env/basic_data/{}/{}_default'.format(parameters.data_name,control_variable_name)
        else:
            folder_name =  'basic_env/basic_data/{}/{}_{}'.format(parameters.data_name,control_variable_name,control_variable_value)
    
    filename = 'basic_data_{}.pkl'.format(lab_time)
    #######################
    basic_data_dict = load_data('{}/{}'.format(folder_name,filename))

    experiment_record = Experiment_record()   


    ###############################
    original_matrix = basic_data_dict['ground_truth_dataset']
    original_matrix_copy = original_matrix.copy()
    ###############################

    #################################
    trust_matrix = basic_data_dict['trust_matrix']
    sparse_matrix = basic_data_dict['sparse_matrix']

    ################################
    data_mean = np.mean(sparse_matrix[sparse_matrix != 0])
    data_std  = np.std(sparse_matrix[sparse_matrix != 0])
    #######################
    sparse_matrix[sparse_matrix==0] = np.nan
    sparse_nor_matrix = (sparse_matrix - data_mean)/data_std

    original_nor_matrix = (original_matrix_copy - data_mean)/data_std
    original_matrix_copy = original_matrix.copy()


    sparse_nor_matrix = np.nan_to_num(sparse_nor_matrix)

    sparse_matrix = torch.tensor(sparse_nor_matrix, dtype=torch.float32).to(device)  
    sparse_matrix
    original_matrix = torch.tensor(original_matrix, dtype=torch.float32).to(device) 
    original_nor_matrix = torch.tensor(original_nor_matrix, dtype=torch.float32).to(device)  # (N,T)
    data_mean = torch.tensor(data_mean, dtype=torch.float32).to(device)  # (N,T)
    data_std = torch.tensor(data_std, dtype=torch.float32).to(device)  # (N,T)


    mask = torch.where(sparse_matrix != 0, torch.tensor(1, device=sparse_matrix.device), torch.tensor(0, device=sparse_matrix.device))


    # Move data to the GPU
    sparse_matrix = torch.tensor(sparse_matrix, dtype=torch.float32).to(device)  
    original_matrix = torch.tensor(original_matrix, dtype=torch.float32).to(device)
    original_matrix_copy = torch.tensor(original_matrix_copy, dtype=torch.float32).to(device)

    ##################

    input_dim_T = sparse_matrix.size(0)
    input_dim_S = sparse_matrix.size(1)
    ########

    d_model_T = int(parameters.d_model_coe * input_dim_T)
    d_model_S = int(parameters.d_model_coe * input_dim_S)


    d_model_S = get_next_divisible(d_model_S,parameters.num_heads)
    
    d_model_T = get_next_divisible(d_model_T,parameters.num_heads)


    r_T = int(0.5 * input_dim_T )
    r_S = int(0.5 * input_dim_S )

    dropout = parameters.dropout_for_ST 

    
    model = TransformerCompletionModel(input_dim_T=input_dim_T,input_dim_S=input_dim_S, num_heads = parameters.num_heads, num_layers=parameters.num_layers,dropout = dropout).to(device)


    scale_for_trust = parameters.scale_for_trust #scale for trust 

    

    scale_for_trust = torch.tensor(scale_for_trust, dtype=torch.float32).to(device)

    trust_matrix = torch.tensor(trust_matrix, dtype=torch.float32).to(device)

    ##################

    criterion = nn.MSELoss(reduction="none")
    optimizer = optim.Adam(model.parameters(), lr=parameters.lr)


    #################
    pe_model_T = PositionalEncoding(d_model_T, dropout, max_len=parameters.pe_max_len)# 
    pe_model_S = PositionalEncoding(d_model_S, dropout, max_len=parameters.pe_max_len)# 

    
    pe_matrix_T = pe_model_T.forward(torch.zeros(sparse_matrix.size(1),d_model_T))
    pe_matrix_S = pe_model_S.forward(torch.zeros(sparse_matrix.size(0),d_model_S)) 


    # TTDI training
    epochs = parameters.epochs

    
    for p in model.parameters():
        if p.dim() > 1:
            nn.init.xavier_uniform_(p)

    ############################
    def func(x):
        return parameters.trust_weight * x ** parameters.trust_power       
    ##############################

    trust_matrix = func(trust_matrix)
    

    #early stopping setting
    best_val_loss = 0 
    min_delta = parameters.min_delta 
    counter = 0 
    patience = parameters.patience  

    import time 

    start_time = time.time()

    with tqdm(total=epochs) as pbar: #
        for epoch in range(epochs):
            #
            optimizer.zero_grad()


            # 
            output = model(sparse_matrix.T,pe_matrix_T,pe_matrix_S,scale_for_trust).squeeze()  #

            loss = criterion(output*mask.T , sparse_matrix.T*mask.T )
            

            l2_reg_for_param = torch.tensor(0.).to(device) 
            for param in model.parameters():

                if param.dim() > 1:
                    l2_reg_for_param += torch.norm(param)**2  


            loss = loss * trust_matrix.T 

            ##################
            loss = 1/(2*sparse_matrix.T.size(0)) * loss.sum() + parameters.norm_weight * (1/2 * l2_reg_for_param )

            loss.mean().backward()
            
            optimizer.step()

            if epoch > parameters.epoch_start_patience :
                if  best_val_loss  == 0:
                    best_val_loss = loss.mean()
                    best_model_state = copy.deepcopy(model.state_dict())  

                if loss.mean() < best_val_loss - min_delta:
                    
                    best_val_loss = loss.mean()
                    counter = 0
                    best_model_state = copy.deepcopy(model.state_dict())  
                    
                else:
                    counter += 1 

                    if counter >= patience:
                        break
  

            pbar.set_postfix(loss=f"{loss.mean():f}")
            pbar.update(1)


    rmse_list = []
    outputs = []
    originals = []      

    model = TransformerCompletionModel(input_dim_T=input_dim_T,input_dim_S=input_dim_S, num_heads = parameters.num_heads, num_layers=1,dropout = dropout).to(device)

    model.load_state_dict(best_model_state)

    ##################
    output = model(sparse_matrix.T,pe_matrix_T,pe_matrix_S,scale_for_trust).squeeze()   #
    
    end_time = time.time()

    experiment_time = end_time - start_time

    
    
    #
    output = (output.T * data_std + data_mean).T

    ####################
    outputs.append(output[sparse_matrix.T == 0])
    originals.append(original_matrix.T[sparse_matrix.T == 0])
    
    rmse_value=torch.sqrt(torch.mean((originals[0] - outputs[0])** 2))
    mae_value=torch.mean(torch.abs(originals[0] - outputs[0]))

    original_matrix.T[sparse_matrix.T == 0] = output[sparse_matrix.T == 0]

    #
    experiment_record.rmse = rmse_value
    experiment_record.mae = mae_value
    experiment_record.completed_matrix = output.T
    experiment_record.sparse_matrix = sparse_matrix

   
    ########################
    if len(sys.argv) == 7:
           
        if sys.argv[-1] == 'rbd_trust_level':
            experiment_record_folder_name = 'lab_value_save/{}/{}_mean_{}_std_{}'.format(parameters.data_name,control_variable_name,control_variable_value1,control_variable_value2)
        elif sys.argv[-1] == 'rbd_dropout':
            experiment_record_folder_name = 'lab_value_save/{}/{}_missing_ratio_{}_dropout_{}'.format(parameters.data_name,control_variable_name,control_variable_value1,control_variable_value2)
        elif sys.argv[-1] == 'ubd_trust_threashold':
            experiment_record_folder_name = 'lab_value_save/{}/{}_weight_{}_power_{}'.format(parameters.data_name,control_variable_name,control_variable_value1,control_variable_value2)            
        elif sys.argv[-1] == 'rbd_num_heads_with_sparse_ratio':
            experiment_record_folder_name = 'lab_value_save/{}/{}_missing_ratio_{}_num_heads_{}'.format(parameters.data_name,control_variable_name,control_variable_value1,control_variable_value2)
        elif sys.argv[-1] == 'rbd_num_heads_with_slot_number':
            experiment_record_folder_name = 'lab_value_save/{}/{}_slot_number_{}_num_heads_{}'.format(parameters.data_name,control_variable_name,control_variable_value1,control_variable_value2)
        elif sys.argv[-1] == 'rbd_emb_dim_with_sparse_ratio':
            experiment_record_folder_name = 'lab_value_save/{}/{}_missing_ratio_{}_emb_dim_{}'.format(parameters.data_name,control_variable_name,control_variable_value1,control_variable_value2)
        elif sys.argv[-1] == 'rbd_emb_dim_with_slot_number':
            experiment_record_folder_name = 'lab_value_save/{}/{}_slot_number_{}_emb_dim_{}'.format(parameters.data_name,control_variable_name,control_variable_value1,control_variable_value2)
        elif sys.argv[-1] == 'ubd_transformer_param':
            experiment_record_folder_name = 'lab_value_save/{}/{}_multi_heads_num_{}_d_model_coe_{}'.format(parameters.data_name,control_variable_name,control_variable_value1,control_variable_value2)   

    else:
        experiment_record_folder_name = 'lab_value_save/{}/{}_{}'.format(parameters.data_name,control_variable_name,control_variable_value)    
    
    experiment_record_file_name = 'TTDI_experiment_record_{}.pkl'.format(lab_time)

    import os
    if not os.path.exists(experiment_record_folder_name):  #
        os.makedirs(experiment_record_folder_name)
    
    save_data(experiment_record, '{}/{}'.format(experiment_record_folder_name,experiment_record_file_name))
    print('{}/{}'.format(experiment_record_folder_name,experiment_record_file_name),"Inference_RMSE_Loss: {}".format(rmse_value.item()))



