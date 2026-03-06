#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Script Name: merged_in32_far4_cnn_weighted_skiploaded.py
Script location:  /mnt/disk3/rawData/Hema_data/merged_in32_far4_cnn_weighted_skiploaded.py

Description: this file is prepared for training the 6 hr cadwence data, with input as 10 min averaged ones

The skip connections are as
last frame -- > decoder1-->decoder 2--> decoder 3--->decoder4
ARs in farside ar thresholded at level -0.14, to increase signal to noise 

Author: Hemapriya
Date: 2026-01-27

#Jan 7
#changed- input dataset, farside to 8, masked the leftside of farside
"""

#import all libraries
import astropy
from astropy import io
from astropy.io import fits
import numpy as np
import os
import pandas as pd
import matplotlib.pyplot as plt
import pickle
import gc

from collections import Counter
from imblearn.over_sampling import RandomOverSampler

##pytorch libraries
import torch
from torchvision import transforms
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torch.utils.data import DataLoader, TensorDataset


import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torchinfo import summary

import math
#from skimage.metrics import structural_similarity as ssim
from torchmetrics.functional import structural_similarity_index_measure as ssim
from matplotlib.backends.backend_pdf import PdfPages



#  load train and validation dataset
mag_train_dataset = torch.load("/mnt/disk3/rawData/Hema_data/Gong_data/ten_min_average/farside_ar_merged_10min_train_dataset.pt")
mag_val_dataset   = torch.load("/mnt/disk3/rawData/Hema_data/Gong_data/ten_min_average/farside_ar_merged_10min_val_dataset.pt")

# Create the DataLoader
batchsize=16
train_loader = DataLoader(mag_train_dataset, batch_size=batchsize,drop_last=True)
val_loader = DataLoader(mag_val_dataset, batch_size=batchsize,drop_last=True)





class ForecastUNet(nn.Module):
    def __init__(self, in_ch=1, out_ch=1, dropout_prob=0.2, latent_ch=64):
        super(ForecastUNet, self).__init__()

        # ---- Encoder (2D applied per-frame) ----
        self.enc1 = nn.Sequential(
            nn.Conv2d(in_ch, 8, 3, padding=1), 
            nn.BatchNorm2d(8),
            nn.ReLU(),
            nn.Conv2d(8, 8, 3, padding=1), 
            nn.BatchNorm2d(8),
            nn.ReLU()
            
        )
        self.pool1 = nn.MaxPool2d(2)   # 128 → 64

        self.enc2 = nn.Sequential(
            nn.Conv2d(8, 16, 3, padding=1), 
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.Conv2d(16, 16, 3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU()
        )
        self.pool2 = nn.MaxPool2d(2)   # 64 → 32

        self.enc3 = nn.Sequential(
            nn.Conv2d(16, 32, 3, padding=1), 
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.Conv2d(32, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.Dropout2d(dropout_prob)
        )
        self.pool3 = nn.MaxPool2d(2)   # 32 → 16

        self.enc4 = nn.Sequential(
            nn.Conv2d(32, 64, 3, padding=1), 
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.Conv2d(64, 64, 3, padding=1), 
            nn.BatchNorm2d(64),
            nn.ReLU()
        )
        self.pool4 = nn.MaxPool2d(2)   # 16 → 8
        
    # ---- Encoder (farside 2D applied per-frame) ----
        self.far_enc1 = nn.Sequential(
            nn.Conv2d(in_ch, 8, 3, padding=1), 
            nn.BatchNorm2d(8),
            nn.ReLU(),
            nn.Conv2d(8, 8, 3, padding=1), 
            nn.BatchNorm2d(8),
            nn.ReLU()
            
        )
        self.far_pool1 = nn.MaxPool2d(2)   # 128 → 64

        self.far_enc2 = nn.Sequential(
            nn.Conv2d(8, 16, 3, padding=1), 
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.Conv2d(16, 16, 3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU()
        )
        self.far_pool2 = nn.MaxPool2d(2)   # 64 → 32

        self.far_enc3 = nn.Sequential(
            nn.Conv2d(16, 32, 3, padding=1), 
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.Conv2d(32, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.Dropout2d(dropout_prob)
        )
        self.far_pool3 = nn.MaxPool2d(2)   # 32 → 16

        self.far_enc4 = nn.Sequential(
            nn.Conv2d(32, 64, 3, padding=1), 
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.Conv2d(64, 64, 3, padding=1), 
            nn.BatchNorm2d(64),
            nn.ReLU()
        )
        self.far_pool4 = nn.MaxPool2d(2)   # 16 → 8

        #_____________temporal conv_____________________#
        
        
        self.temporal_conv = nn.Sequential(
            nn.Conv3d(latent_ch, latent_ch, kernel_size=(3,3,3), padding=(1,1,1)),
            nn.ReLU(),
            nn.Dropout3d(dropout_prob),
            nn.Conv3d(latent_ch, latent_ch//2, kernel_size=(1,1,1)),
            nn.ReLU(),
            nn.Dropout3d(dropout_prob),
            nn.Conv3d(latent_ch//2, latent_ch*4, kernel_size=(32,1,1))
        )

      # ---- Decoder (per future frame) ----
        self.up14 = nn.ConvTranspose2d(latent_ch, 64, kernel_size=2, stride=2)
        self.dec14 = nn.Sequential(
            nn.Conv2d(64+64, 64,  3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.Dropout2d(dropout_prob),
            nn.Conv2d(64, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU()
        )
        
   

        self.up13 = nn.ConvTranspose2d(64, 32, kernel_size=2, stride=2)
        self.dec13 = nn.Sequential(
            nn.Conv2d(32+32, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.Conv2d(32, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU()
        )
 

        self.up12 = nn.ConvTranspose2d(32, 16, kernel_size=2, stride=2)
        self.dec12 = nn.Sequential(
            nn.Conv2d(16 + 16 , 16, 3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.Conv2d(16,16, 3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU()
        )
        

        self.up11 = nn.ConvTranspose2d(16, 8, kernel_size=2, stride=2)
        self.dec11 = nn.Sequential(
            nn.Conv2d(8 + 8 , 8, 3, padding=1),
            nn.BatchNorm2d(8),
            nn.ReLU(),
            nn.Conv2d(8,8, 3, padding=1),
            nn.BatchNorm2d(8),
            nn.ReLU()
        )

        self.final_conv1 = nn.Conv2d(8, out_ch, kernel_size=1)

        #________________________________**_________________________________________________
        
        self.up24 = nn.ConvTranspose2d(latent_ch, 64, kernel_size=2, stride=2)
        self.dec24 = nn.Sequential(
            nn.Conv2d(64+64+64, 64,  3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.Dropout2d(dropout_prob),
            nn.Conv2d(64, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU()
        )
        
   

        self.up23 = nn.ConvTranspose2d(64, 32, kernel_size=2, stride=2)
        self.dec23 = nn.Sequential(
            nn.Conv2d(32+32+32, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.Conv2d(32, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU()
        )
 

        self.up22 = nn.ConvTranspose2d(32, 16, kernel_size=2, stride=2)
        self.dec22 = nn.Sequential(
            nn.Conv2d(16 + 16 + 16, 16, 3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.Conv2d(16,16, 3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU()
        )
        

        self.up21 = nn.ConvTranspose2d(16, 8, kernel_size=2, stride=2)
        self.dec21 = nn.Sequential(
            nn.Conv2d(8 + 8 + 8, 8, 3, padding=1),
            nn.BatchNorm2d(8),
            nn.ReLU(),
            nn.Conv2d(8,8, 3, padding=1),
            nn.BatchNorm2d(8),
            nn.ReLU()
        )

        self.final_conv2 = nn.Conv2d(8, out_ch, kernel_size=1)

#________________________________**_________________________________________________

        
        self.up34 = nn.ConvTranspose2d(latent_ch, 64, kernel_size=2, stride=2)
        self.dec34 = nn.Sequential(
            nn.Conv2d(64+64+64, 64,  3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.Dropout2d(dropout_prob),
            nn.Conv2d(64, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU()
        )
        
   

        self.up33 = nn.ConvTranspose2d(64, 32, kernel_size=2, stride=2)
        self.dec33 = nn.Sequential(
            nn.Conv2d(32+32+32, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.Conv2d(32, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU()
        )
 

        self.up32 = nn.ConvTranspose2d(32, 16, kernel_size=2, stride=2)
        self.dec32 = nn.Sequential(
            nn.Conv2d(16 + 16 + 16, 16, 3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.Conv2d(16,16, 3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU()
        )
        

        self.up31 = nn.ConvTranspose2d(16, 8, kernel_size=2, stride=2)
        self.dec31 = nn.Sequential(
            nn.Conv2d(8 + 8 + 8, 8, 3, padding=1),
            nn.BatchNorm2d(8),
            nn.ReLU(),
            nn.Conv2d(8,8, 3, padding=1),
            nn.BatchNorm2d(8),
            nn.ReLU()
        )

        self.final_conv3 = nn.Conv2d(8, out_ch, kernel_size=1)

        #________________________________**_________________________________________________
        
        self.up44 = nn.ConvTranspose2d(latent_ch, 64, kernel_size=2, stride=2)
        self.dec44 = nn.Sequential(
            nn.Conv2d(64+64+64, 64,  3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.Dropout2d(dropout_prob),
            nn.Conv2d(64, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU()
        )
        
   

        self.up43 = nn.ConvTranspose2d(64, 32, kernel_size=2, stride=2)
        self.dec43 = nn.Sequential(
            nn.Conv2d(32+32+32, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.Conv2d(32, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU()
        )
 

        self.up42 = nn.ConvTranspose2d(32, 16, kernel_size=2, stride=2)
        self.dec42 = nn.Sequential(
            nn.Conv2d(16 + 16 + 16, 16, 3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.Conv2d(16,16, 3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU()
        )
        

        self.up41 = nn.ConvTranspose2d(16, 8, kernel_size=2, stride=2)
        self.dec41 = nn.Sequential(
            nn.Conv2d(8 + 8 + 8, 8, 3, padding=1),
            nn.BatchNorm2d(8),
            nn.ReLU(),
            nn.Conv2d(8,8, 3, padding=1),
            nn.BatchNorm2d(8),
            nn.ReLU()
        )

        self.final_conv4 = nn.Conv2d(8, out_ch, kernel_size=1)

        self.farside_proj = nn.Conv3d(latent_ch, latent_ch, kernel_size=1)
        
        self.farside_attn = nn.Conv2d(64, 1, kernel_size=1)
        
        
        #self.gate_conv = nn.Conv2d(latent_ch, out_channels_of_skip, kernel_size=1)
        self.gate4 = nn.Conv2d(64, 64, kernel_size=1) # For s4_last
        self.gate3 = nn.Conv2d(32, 32, kernel_size=1) # For s3_last
        self.gate2 = nn.Conv2d(16, 16, kernel_size=1) # For s2_last
        self.gate1 = nn.Conv2d(8, 8,  kernel_size=1) # For s1_last
        

        #________________________________**_________________________________________________

    def forward(self, xin,xfar):
        B, T_in, C, H, W = xin.shape  # [B, 32, 1, 128, 128]
        _, T_far, _,_,_ = xfar.shape

        #encoder ----
        xin = xin.view(B*T_in, C, H, W)
        s1 = self.enc1(xin); p1 = self.pool1(s1)
        s2 = self.enc2(p1); p2 = self.pool2(s2)
        s3 = self.enc3(p2); p3 = self.pool3(s3)
        s4 = self.enc4(p3); p4 = self.pool4(s4)
        
        x_far = xfar.view(B*T_far, C, H, W)
        sf1 = self.far_enc1(x_far); pf1 = self.far_pool1(sf1)
        sf2 = self.far_enc2(pf1); pf2 = self.far_pool2(sf2)
        sf3 = self.far_enc3(pf2); pf3 = self.far_pool3(sf3)
        sf4 = self.far_enc4(pf3); pf4 = self.far_pool4(sf4)
  	 	
        s1_seq = s1.view(B, T_in, s1.shape[1], s1.shape[2], s1.shape[3])
        s2_seq = s2.view(B, T_in, s2.shape[1], s2.shape[2], s2.shape[3])
        s3_seq = s3.view(B, T_in, s3.shape[1], s3.shape[2], s3.shape[3])
        s4_seq = s4.view(B, T_in, s4.shape[1], s4.shape[2], s4.shape[3])

        #last frame 32nd day is sued as sip connections

        s1_last, s2_last, s3_last, s4_last = s1_seq[:, -1], s2_seq[:, -1], s3_seq[:, -1], s4_seq[:, -1]

        #reshape


        
        p4_seq = p4.view(B, T_in, p4.shape[1], p4.shape[2], p4.shape[3])
        p4_for_temporal = p4_seq.permute(0, 2, 1, 3, 4)

        pf4_seq = pf4.view(B, T_far, pf4.shape[1], pf4.shape[2], pf4.shape[3])
        pf4_for_temporal = pf4_seq.permute(0, 2, 1, 3, 4)

    
        pf_summary = pf4_for_temporal.mean(dim=2, keepdim=True) #take mean of farside channels
        
        #merged = torch.cat([p4_for_temporal, self.farside_proj(pf_summary).repeat(1,1,T_in,1,1)], dim=1)
        #enc_merged = self.fusion_conv(merged) # 1x1 conv to reduce channels back to latent_ch
        
        #enc_merged_farside = p4_for_temporal + self.farside_proj(pf_summary) #add input encoder and farside attention(farside_proj)
   
        
        
        pf_spatial = pf_summary.squeeze(2)       # (B, 64, 8, 8)
        pf_denoised = F.avg_pool2d(pf_spatial, kernel_size=3, stride=1, padding=1)
        attn_logits = self.farside_attn(pf_denoised)  # (B, 1, 8, 8)
        B, _, H, W = attn_logits.shape
        
        attn = torch.softmax(attn_logits.view(B, -1), dim=1).view(B, 1, H, W)
  
        pf_attended = pf_spatial * attn  * (H * W)  # (B, 64, 8, 8)
        pf_attended = pf_attended.unsqueeze(2)  # (B, 64, 1, 8, 8)
        
        enc_merged = p4_for_temporal + self.farside_proj(pf_attended)
    #temporal conv for predictions
        bottleneck = self.temporal_conv(enc_merged)
        bottleneck= bottleneck.squeeze(2).contiguous()
        #bottleneck = bottleneck[:, :, -4:, :, :] #last 4 timesteps  [B,64,8,8,T]
        bottleneck = bottleneck.view(B, 4, 64, 8, 8)

    #decoder
        outputs = []
        
        farside_feat = self.farside_proj(pf_attended).squeeze(2) # (B, 64, 8, 8)
        for t in range(4):
            # 1. Get the base bottleneck
            z = bottleneck[:, t]

            # 2. Residual Injection (Goal 2: Emergence)
            # Inject farside signal for Day 3 and 4 BEFORE gate calculation
            if t >= 2:
                z = z + farside_feat 

            # 3. Dynamic Gating (Now farside-aware)
            # These gates now 'know' if an AR is coming and can mask the skip connections
            gate4 = torch.sigmoid(self.gate4(s4_last))  # (B, 64, 8, 8)
            gate3 = torch.sigmoid(self.gate3(s3_last))  # (B, 32, 16, 16)
            gate2 = torch.sigmoid(self.gate2(s2_last))  # (B, 16, 32, 32)
            gate1 = torch.sigmoid(self.gate1(s1_last))  # (B, 8, 64, 64)

            skip_weight = 1.0 - (t * 0.25)
            if t == 0:

                
                
                
                d4 = self.up14(z); 
                d4 = torch.cat((s4_last*gate4, d4), dim=1); d4 = self.dec14(d4)
                d3 = self.up13(d4); 
                d3 = torch.cat((s3_last*gate3, d3), dim=1); d3 = self.dec13(d3)
                d2 = self.up12(d3); 
                d2 = torch.cat((s2_last*gate2, d2), dim=1); d2 = self.dec12(d2)
                d1 = self.up11(d2); 
                d1 = torch.cat((s1_last*gate1, d1), dim=1); d1 = self.dec11(d1)
                out = self.final_conv1(d1)
                #saving for next decoder skip connections
                prev_skips = (d1, d2, d3, d4)


            elif t == 1:
        
                
                d4 = self.up24(z); 
                d4 = torch.cat((s4_last*gate4*skip_weight, prev_skips[3],d4), dim=1); d4 = self.dec24(d4)
                d3 = self.up23(d4); d3 = torch.cat((s3_last*gate3*skip_weight, prev_skips[2],d3), dim=1); d3 = self.dec23(d3)
                d2 = self.up22(d3); d2 = torch.cat((s2_last*gate2*skip_weight, prev_skips[1],d2), dim=1); d2 = self.dec22(d2)
                d1 = self.up21(d2); d1 = torch.cat((s1_last*gate1*skip_weight, prev_skips[0],d1), dim=1); d1 = self.dec21(d1)
                out = self.final_conv2(d1)
                 
                prev_skips = (d1, d2, d3, d4)

            elif t == 2:
                
            
                
                
                d4 = self.up34(z); d4 = torch.cat((s4_last*gate4*skip_weight, prev_skips[3],d4), dim=1); d4 = self.dec34(d4)
                d3 = self.up33(d4); d3 = torch.cat((s3_last*gate3*skip_weight, prev_skips[2],d3), dim=1); d3 = self.dec33(d3)
                d2 = self.up32(d3); d2 = torch.cat((s2_last*gate2*skip_weight, prev_skips[1],d2), dim=1); d2 = self.dec32(d2)
                d1 = self.up31(d2); d1 = torch.cat((s1_last*gate1*skip_weight, prev_skips[0],d1), dim=1); d1 = self.dec31(d1)
                out = self.final_conv3(d1)
                
                prev_skips = (d1, d2, d3, d4)
            

            elif t == 3:
                
         
                d4 = self.up44(z) ; d4 = torch.cat((s4_last*gate4*skip_weight, prev_skips[3],d4), dim=1); d4 = self.dec44(d4)
                d3 = self.up43(d4); d3 = torch.cat((s3_last*gate3*skip_weight, prev_skips[2],d3), dim=1); d3 = self.dec43(d3)
                d2 = self.up42(d3); d2 = torch.cat((s2_last*gate2*skip_weight, prev_skips[1],d2), dim=1); d2 = self.dec42(d2)
                d1 = self.up41(d2); d1 = torch.cat((s1_last*gate1*skip_weight, prev_skips[0],d1), dim=1); d1 = self.dec41(d1)
                out = self.final_conv4(d1)
                prev_skips = (d1, d2, d3, d4)
                
                

            outputs.append(out)
        return torch.stack(outputs, dim=1)


#--------------------------------------------------------------------------------------------------#
from torchinfo import summary
model = ForecastUNet()
model.to("cuda:1" if torch.cuda.is_available() else "cpu")
print("summary of the model")
print(summary(model, input_size=[(16, 32,1, 128, 128),(16,4,1,128,128)]))
#--------------------------------------------------------------------------------------------------#
def create_disk_mask(h=128, w=128, radius = 62, device='cpu'): 
    Y, X = torch.meshgrid(torch.arange(h), torch.arange(w)) 
    dist = torch.sqrt((X - w // 2)**2 + (Y - h // 2)**2) 
    mask = (dist <= radius).float() 
    return mask.to(device)

device = torch.device("cuda:1" if torch.cuda.is_available() else "cpu")

#maskleftside
def mask_leftside(input_img):
    mask = create_disk_mask(h=128, w=128, radius=56, device='cpu')
    B,H,W = input_img.shape
    mask = mask.bool().unsqueeze(0).expand(B, H, W) 
    masked_img = input_img.clone() 
    masked_img[:, :, :W//2] = 0
    masked_img[~mask]=0
   
    return masked_img

def initialize_fresh_model(model_name,scheduler_rate,lrd, wd):
    torch.cuda.empty_cache()
    gc.collect()
    device = torch.device("cuda:1" if torch.cuda.is_available() else "cpu")
    model = model_name
    model = model.to(device)
    optimizer =  torch.optim.Adam(model.parameters(), lr=lrd, weight_decay=wd) 
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=scheduler_rate, patience=5, verbose=True)

    #scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
     #   optimizer, mode='min', factor=0.95, patience=10, verbose=True
    #)
    return model, optimizer,scheduler




mse_loss_fn = nn.MSELoss(reduction='none')
mae_loss_fn= nn.L1Loss(reduction='none')


def weighted_mae_mask(output, target,amp_factor):
    #loss_fn_per_element = nn.MSELoss(reduction='none')
    loss_fn_per_element=nn.L1Loss(reduction='none')
    per_element_loss = loss_fn_per_element(output, target)
   
    B, C, H, W = target.shape
    device = target.device
    disk_mask = create_disk_mask(H, W, radius = 62, device=device)
    
    mask = disk_mask.unsqueeze(0).unsqueeze(0).expand(B, C, H, W)
    emp_weight = (torch.abs(target) + 0.1) ** 2
    emp_weight1=torch.abs(target) 
    weighted_loss = emp_weight1 * per_element_loss * mask
    #amplified_mse = amp_factor * weighted_loss
    amplified_mae = amp_factor * weighted_loss
    
    valid_pixels = mask[0,0].sum()
    return amplified_mae.sum() / valid_pixels


def peak_loss(output, target):
    B, C, H, W = target.shape
    disk_mask = create_disk_mask(H, W, radius = 62, device=device)
    mask = disk_mask.unsqueeze(0).unsqueeze(0).expand(B, C, H, W)
    
    pred_peak = torch.max(torch.abs(output * mask))
    tgt_peak  = torch.max(torch.abs(target * mask))
    return torch.abs(pred_peak - tgt_peak)


def flux_loss(output, target):
    B, C, H, W = target.shape
    disk_mask = create_disk_mask(H, W, radius = 62, device=device)
    mask = disk_mask.unsqueeze(0).unsqueeze(0).expand(B, C, H, W)
    flux_pred = (output * mask).sum(dim=[1,2,3])
    flux_true = (target * mask).sum(dim=[1,2,3])
    return torch.mean(torch.abs(flux_pred - flux_true) / (torch.abs(flux_true) + 1e-6))

def relative_mae_loss(output,target,eps=0.05):
    B, C, H, W = target.shape
    disk_mask = create_disk_mask(H, W, radius = 62, device=device)
    mask = disk_mask.unsqueeze(0).unsqueeze(0).expand(B, C, H, W)
    diff = torch.abs(output - target)
    denom = torch.abs(target) + eps
    rel_error = diff / denom
    relative_maeloss = (rel_error * mask).sum() / mask.sum()

    return relative_maeloss
    

def flux_mag_loss(output,target): 
    B, C, H, W = target.shape 
    device = target.device 
    disk_mask = create_disk_mask(H, W, radius = 62, device=device) 
    mask = disk_mask.unsqueeze(0).unsqueeze(0).expand(B, C, H, W) 
    valid_pixels = mask[0,0].sum() 
    abs_output_flux = (torch.abs(output) * mask).sum(dim=(1, 2, 3)) 
    abs_target_flux = (torch.abs(target) * mask).sum(dim=(1, 2, 3)) 
    flux_penalty = torch.mean(torch.abs(abs_output_flux - abs_target_flux) / valid_pixels) 
    return flux_penalty


def ssim_loss_fn(output, target,ksize,sigma_ssim): 
    B, C, H, W = target.shape
    device = output.device
    disk_mask = create_disk_mask(H, W, radius = 62, device=device)
    mask = disk_mask.unsqueeze(0).unsqueeze(0).expand(B, C, H, W) 
    #output_m=output*mask
    #target_m=target*mask
    ssim_loss = 1 - ssim(output, target, data_range=2, sigma=sigma_ssim, kernel_size=ksize) 
    ssim_loss_map=(ssim_loss * mask).sum() / mask.sum()
    #changed to 1.5, as pixel target -1,-0.5,0.5 return ssim_loss.mean()
    return ssim_loss_map

class DifferentiableHistogramLoss(nn.Module):
    '''
    weight=max(0,1-(1/gamma_k(B_ij-mean_k))) #k bins
    get mean(weight*B_ij)
    '''
    def __init__(self, num_bins=40, init_min= -1.0, init_max= 1.0):
        super().__init__()
        self.num_bins = num_bins
        
        self.mu = nn.Parameter(torch.linspace(init_min, init_max, num_bins))
        
        # Learn γ_k
        self.gamma = nn.Parameter(torch.full((num_bins,), 0.1))   #initliziny by 0.1
    '''  
    def compute_histogram(self, B):
        """
        B: tensor of shape [B, H, W]
        Returns: histogram of shape [B, num_bins]
        """
        B_batch = B.shape[0]
        pixels = B.view(B_batch, -1, 1)    
        mu = self.mu.view(1, 1, -1)        # [1, 1, K]
        gamma = self.gamma.view(1, 1, -1)  # [1, 1, K]
        
        # ψ_k computation
        weight = 1 - torch.abs(pixels - mu) / (gamma + 1e-8)

        weight = torch.clamp(weight, min=0)   #max(0, ...)
        
        # Sum over all pixels
        hist = weight.sum(dim=1)  # [B, K]
        return hist
    '''
    def compute_histogram(self, B):
        B_batch, C, H, W = B.shape
        K = self.num_bins
        device = B.device

        B = B.view(B_batch * C, H * W).detach()  # flatten

        # hist accumulator
        hist = torch.zeros((B_batch * C, K), device=device)

        # process 1 bin at a time (not all 40 bins at once)
        for k in range(K):
            mu_k = self.mu[k]
            gamma_k = self.gamma[k]

            # compute weight for one bin only
            w = 1 - torch.abs(B - mu_k) / (gamma_k + 1e-8)
            w = torch.clamp(w, min=0)
            hist[:, k] = w.sum(dim=1)

        return hist.view(B_batch, C, K).sum(dim=1)

    def forward(self, pred, gt):

        hist_pred = self.compute_histogram(pred)
        hist_gt = self.compute_histogram(gt)
        
        # Total Variation distance between histograms
        loss = torch.mean(torch.abs(hist_pred - hist_gt))
        return loss    

def gradient_loss(output, target):
    '''
    E= gradBpred-gradBtarget
    gradient(I)=sqrt(gx(I)**2+gy(I)**2)
    gx(I)= Gx*I
    gy(I)=Gy*I
    '''
    B, C, H, W = target.shape 
    device = target.device 
    disk_mask = create_disk_mask(H, W, radius = 62, device=device) 
    mask = disk_mask.unsqueeze(0).unsqueeze(0).expand(B, C, H, W) 
    
    sobel_x = torch.tensor([[-1,0,1],[-2,0,2],[-1,0,1]], dtype=torch.float32, device=device).view(1,1,3,3).repeat(C,1,1,1)
    sobel_y = torch.tensor([[1,2,1],[0,0,0],[-1,-2,-1]], dtype=torch.float32, device=device).view(1,1,3,3).repeat(C,1,1,1)

    pred_x = F.conv2d(output, sobel_x, padding=1, groups=output.shape[1])
    pred_y = F.conv2d(output, sobel_y, padding=1, groups=output.shape[1])
    tgt_x = F.conv2d(target, sobel_x, padding=1, groups=target.shape[1])
    tgt_y = F.conv2d(target, sobel_y, padding=1, groups=target.shape[1])

    grad_pred = torch.sqrt(pred_x**2 + pred_y**2 + 1e-6)
    grad_tgt = torch.sqrt(tgt_x**2 + tgt_y**2 + 1e-6)
    
    loss_mag=F.l1_loss(grad_pred, grad_tgt)
    loss_dir = (F.l1_loss(pred_x, tgt_x) + F.l1_loss(pred_y, tgt_y))
    loss_both = (0.2 * loss_mag + 0.8 * loss_dir) * mask
    

    #return loss_mag
    return (loss_both.sum() / mask.sum())



#spectral weight
def make_radial_freq_weight(H, W, device, min_radius_ratio=0.25):
    """
    Emphasizes mid-to-high spatial frequencies.
    min_radius_ratio = where HF weighting starts (fraction of Nyquist)
    """

    y = torch.linspace(-1, 1, H, device=device)
    x = torch.linspace(-1, 1, W, device=device)
    
    yy, xx = torch.meshgrid(y, x)   
    r = torch.sqrt(xx**2 + yy**2)
    

    r_min = min_radius_ratio
    weight = torch.clamp((r - r_min) / (1 - r_min), min=0.0)
    return weight

def emergence_protect_mask(H, W, device, protect_ratio=0.35, protect_weight=0.2):

    mask = torch.ones((H, W), device=device)
    cut = int(W * protect_ratio)
    mask[:, :cut] = protect_weight
    return mask  

def spectral_loss(output, target, device):
    B, C, H, W = target.shape 
    device = target.device 
    disk_mask = create_disk_mask(H, W, radius = 62, device=device) 
    mask = disk_mask.unsqueeze(0).unsqueeze(0).expand(B, C, H, W) 
    
    freq_weight = make_radial_freq_weight(H, W, device)
    freq_weight = freq_weight.unsqueeze(0).unsqueeze(0)
    spatial_mask = emergence_protect_mask(H, W, device, protect_ratio=0.35)
    spatial_mask = spatial_mask.unsqueeze(0).unsqueeze(0)
    


    # apply disk mask
    pred_m = output * mask * spatial_mask
    tgt_m  = target * mask * spatial_mask

    # FFT (orthonormal for stability)
    F_pred = torch.fft.fft2(pred_m, norm='ortho')
    F_tgt  = torch.fft.fft2(tgt_m,  norm='ortho')

    # magnitude spectrum (ignore phase)
    A_pred = torch.abs(F_pred)
    A_tgt  = torch.abs(F_tgt)

    # weighted L1 loss in frequency domain
    loss = torch.mean(freq_weight * torch.abs(A_pred - A_tgt))
    return loss




def combined_weight(output,target,mae_ssim_ratio,amp_factor,ksize,flux_weight,sigma_ssim,grad_weight,device): 
    weighted_mae_loss = weighted_mae_mask(output, target, amp_factor) 
    avg_mae = mae_loss_fn(output, target).mean() 
    ssim_loss = ssim_loss_fn(output, target,ksize,sigma_ssim) 
    flux_penalty=flux_mag_loss(output,target) 
    grad_l = gradient_loss(output, target)
    #peak_l=peak_loss(output,target)
    spec_l = spectral_loss(output, target, device)
    #relative_loss=relative_mae_loss(output,target)
    #amp_l= 5 * amplitude_loss(output, target)
    
    #hist_loss_fn = DifferentiableHistogramLoss(num_bins=50).to(device)
    #hist_loss = hist_loss_fn(output, target)
    
    #cmbned_loss=(1*weighted_mae_loss) + (hist_weight*hist_loss) + (mae_ssim_ratio * ssim_loss) + (flux_weight*flux_penalty) + (grad_weight*grad_l)
    cmbned_loss=(1*weighted_mae_loss) +  (mae_ssim_ratio * ssim_loss) + (flux_weight*flux_penalty) + (grad_weight*grad_l) + (0.3*spec_l) 
    #print(weighted_mse_loss.shape, ssim_loss.shape, flux_penalty.shape) 
    return cmbned_loss,weighted_mae_loss,ssim_loss,avg_mae,flux_penalty

#train the model 
def train_loop(model_name, train_loader, val_loader, epochs,sr, lr, mae_ssim_ratio, amp_factor,ksize,flux_weight,grad_weight, wd,dr,sigma_ssim): 
    device = torch.device("cuda:1" if torch.cuda.is_available() else "cpu") 
    model, optimizer, scheduler = initialize_fresh_model(model_name,scheduler_rate=sr,lrd=lr, wd=wd)
    print(epochs) 
    
    #epochs=70 print(f"-------epochs = {epochs}, Training for kr={ksize}mae_ssim_ratio={mae_ssim_ratio}_wd_{wd}_lr={lr} started-----------") 
    train_losses_combined, train_losses_weighted_mae, train_losses_ssim, train_losses_avg_mae,train_losses_avg_fluxloss = [], [], [], [],[] 
    val_losses_combined, val_losses_weighted_mae, val_losses_ssim, val_losses_avg_mae,val_losses_avg_fluxloss = [], [], [], [],[] 
    print(next(model.parameters()).device)
    for epoch in range(epochs): 
        torch.cuda.empty_cache() 
        gc.collect() 
        
        model.train() 
        
        
        total_samples = 0 
        
        epoch_loss_combined = 0.0 
        epoch_loss_weighted = 0.0 
        epoch_loss_ssim = 0.0 
        epoch_loss_avg_mae = 0.0 
        epoch_loss_avg_flux_loss=0.0
        
        temporal_penalty=1.2
        for data_input,farside_input, target in train_loader:  
            data_input = data_input.to(device).unsqueeze(2)  
            
            #print(data_input.shape)
            #print(farside_input.shape)
            
            B, C, H, W = farside_input.shape
            #far_threshold = -0.14
            
            farside_pairs = []
            for i in range(0, C, 2):
                train_far_img=mask_leftside(farside_input[:, i+1])
                        
                farside_pairs.append(train_far_img)
                #farside_pairs.append(farside_input[:, i] * farside_input[:, i+1])
            farside_processed = torch.stack(farside_pairs, dim=1)
            farside_processed=farside_processed.to(device).unsqueeze(2) 

            target = target.to(device)

            #print(target.shape) 
            
            forecasted = model(data_input,farside_processed) 
            #print("forecasted:",forecasted.shape)
            #forecasted_4d = forecasted.squeeze(2) # (B, T, 1, H, W) 

            total_loss = 0.0
            train_w_mae=0.0
            train_ssim=0.0
            train_avg_mae=0.0
            train_flux_penalty=0.0
            
            
            for day in range(0,forecasted.shape[1]):
                #temporal_penalty = 1.2
                pred_in_t=forecasted[:,day]
                tar_in_t=target[:,day].unsqueeze(1) 
                weight_t = temporal_penalty ** (day+1)
                combined_loss, w_mae, ssim_loss, avg_mae,flux_penalty = combined_weight(pred_in_t, tar_in_t, mae_ssim_ratio, amp_factor,ksize,flux_weight,sigma_ssim,grad_weight,device) 
                total_loss += weight_t * combined_loss
     
                train_w_mae+=w_mae.item()
                train_ssim+=ssim_loss.item()
                train_avg_mae+=avg_mae.item()
                train_flux_penalty+=flux_penalty.item()
            total_avg_loss = (total_loss/forecasted.shape[1])
            train_w_mae/=forecasted.shape[1]
            train_ssim/=forecasted.shape[1]
            train_avg_mae/=forecasted.shape[1]
            train_flux_penalty/=forecasted.shape[1]
                
                

            
            optimizer.zero_grad() 
            total_avg_loss.backward() 
            optimizer.step() 
            
            epoch_loss_combined += total_avg_loss.item()* data_input.size(0) 
            epoch_loss_weighted += train_w_mae* data_input.size(0) 
            epoch_loss_ssim += train_ssim* data_input.size(0) 
            epoch_loss_avg_mae += train_avg_mae* data_input.size(0) 
            epoch_loss_avg_flux_loss+=train_flux_penalty* data_input.size(0) 
            
            total_samples += data_input.size(0) 
            
        avg_combined = epoch_loss_combined / total_samples 
        avg_w_mae = epoch_loss_weighted / total_samples 
        avg_ssim = epoch_loss_ssim / total_samples 
        avg_avg_mae = epoch_loss_avg_mae / total_samples 
        avg_flux_loss=epoch_loss_avg_flux_loss/total_samples 
            
        train_losses_combined.append(avg_combined) 
        train_losses_weighted_mae.append(avg_w_mae)
        train_losses_ssim.append(avg_ssim) 
        train_losses_avg_mae.append(avg_avg_mae) 
        train_losses_avg_fluxloss.append(avg_flux_loss) 
            
        model.eval() 
        
        val_samples = 0 
        epoch_vloss_combined = 0.0 
        epoch_vloss_weighted = 0.0 
        epoch_vloss_ssim = 0.0 
        epoch_vloss_avg_mae = 0.0 
        epoch_vloss_avg_flux_loss=0.0 
            
        with torch.no_grad(): 
            for val_data,val_farside, val_target in val_loader: 
                    val_data = val_data.to(device).unsqueeze(2)  
                    val_target = val_target.to(device)

                    
                    B, C, H, W = val_farside.shape
                    val_farside_pairs = []
                    for i in range(0, C, 2):
                        val_far_img=mask_leftside(val_farside[:, i+1])
                        val_farside_pairs.append(val_far_img)
                        
                        
              
                    val_farside_processed = torch.stack(val_farside_pairs, dim=1)
           
                    val_farside_processed=val_farside_processed.to(device).unsqueeze(2) 
    

          
                    forecasted_val = model(val_data,val_farside_processed) 
                    
                    #forecasted_val_4d = forecasted_val.squeeze(2) # (B, T, 1, H, W) 
                    #forecasted_val_4d = forecasted_val_4d.reshape(-1, 1, 128, 128) 
                    #val_target_4d = val_target.reshape(-1, 1, 128, 128) 
                    
                    #forecasted_val=forecasted_val.squeeze(2) 
                    
                    val_total_wmae = 0.0
                    val_total_ssim = 0.0
                    val_total_avgmae = 0.0
                    val_total_flux = 0.0
                    
                    val_total_loss = 0.0
                    for v_day in range(0,forecasted_val.shape[1]):
                        #temporal_penalty = 1.2
                        pred_t = forecasted_val[:, v_day]         # [B,1,128,128]
                        #print("Val_target:",val_target.shape)
                        tgt_t  = val_target[:, v_day].unsqueeze(1)   # [B,1,128,128]
                        
                        weight_v = temporal_penalty ** (v_day+1)
                        combined_loss_v, w_mae_v, ssim_v, avg_mae_v,flux_penalty_v = combined_weight(pred_t, tgt_t, mae_ssim_ratio, amp_factor,ksize,flux_weight,sigma_ssim,grad_weight,device)  
                        val_total_loss += weight_v * combined_loss_v
                        

                        val_total_wmae += w_mae_v.item()
                        val_total_ssim += ssim_v.item()
                        val_total_avgmae += avg_mae_v.item()
                        val_total_flux += flux_penalty_v.item()

                        
                        
                    
                    total_avg_loss_v = val_total_loss/forecasted_val.shape[1]
                    val_total_wmae /= forecasted_val.shape[1]
                    val_total_ssim /= forecasted_val.shape[1]
                    val_total_avgmae /= forecasted_val.shape[1]
                    val_total_flux /= forecasted_val.shape[1]
                
                    val_samples += val_data.size(0) 
                    
                    epoch_vloss_combined += total_avg_loss_v.item()* val_data.size(0) 
                    epoch_vloss_weighted += val_total_wmae* val_data.size(0) 
                    epoch_vloss_ssim += val_total_ssim* val_data.size(0) 
                    epoch_vloss_avg_mae += val_total_avgmae* val_data.size(0) 
                    epoch_vloss_avg_flux_loss+=val_total_flux* val_data.size(0) 
                    
        avg_combined_val = epoch_vloss_combined / val_samples 
        avg_w_mae_val = epoch_vloss_weighted / val_samples 
        avg_ssim_val= epoch_vloss_ssim / val_samples 
        avg_avg_mae_val = epoch_vloss_avg_mae / val_samples 
        avg_flux_loss_val=epoch_vloss_avg_flux_loss/val_samples 
                    
        val_losses_combined.append(avg_combined_val) 
        val_losses_weighted_mae.append(avg_w_mae_val) 
        val_losses_ssim.append(avg_ssim_val) 
        val_losses_avg_mae.append(avg_avg_mae_val) 
        val_losses_avg_fluxloss.append(avg_flux_loss_val) 
                
        scheduler.step(avg_combined_val) 

        
        print(f"Epoch [{epoch+1}/{epochs}] - Train Loss: {avg_combined:.4f}, Val Loss: {avg_combined_val:.4f}") 
    return model,train_losses_combined, train_losses_weighted_mae, train_losses_ssim, train_losses_avg_mae, train_losses_avg_fluxloss, val_losses_combined, val_losses_weighted_mae, val_losses_ssim, val_losses_avg_mae , val_losses_avg_fluxloss


def evaluate_model(trained_model, dataloader,amp_factor_rate,kr,sigma_ssim): 
    device = torch.device("cuda:1" if torch.cuda.is_available() else "cpu") 
    trained_model.eval() 
    total_weighted_mae = 0 
    total_avg_mae=0 
    total_ssim = 0 
    flux_loss=0 
    num_batches = 0 
    saving_path="/mnt/disk3/rawData/Hema_data/Gong_data/ten_min_average/evaluation_samples/" 
    print("kernel_size_used to evaluate this model is :",kr) 
    ##check later in the ouput log 
    with torch.no_grad(): 
        for batch_idx, (inpt_img,farside_img, test_img) in enumerate(dataloader): 
            inpt_img = inpt_img.to(device).unsqueeze(2) 
            
            
            test_img=test_img.to(device) 
            #test_img=test_img.unsqueeze(2)
            
            B, C, H, W = farside_img.shape
            #print(farside_img.shape)
            eval_farside_pairs = []
            for i in range(0, C, 2):
                input_far_img=mask_leftside(farside_img[:, i+1])
                
                eval_farside_pairs.append( input_far_img)
                
                #eval_farside_pairs.append(farside_img[:, i] * farside_img[:, i+1])
            eval_farside_processed = torch.stack(eval_farside_pairs, dim=1)
         
            eval_farside_processed = eval_farside_processed.to(device).unsqueeze(2)
            forecasted = trained_model(inpt_img,eval_farside_processed)
            print(forecasted.shape)
            forecasted_4d = forecasted.squeeze(2) 
            print(forecasted_4d.shape)
            #target_4d = test_img.reshape(-1, 1, 128, 128) #print(forecasted_4d.shape) #print(test_img.shape) 
            total_weighted_mae +=weighted_mae_mask(forecasted_4d, test_img,amp_factor=amp_factor_rate) 
            total_avg_mae +=mae_loss_fn(forecasted_4d, test_img) 
            total_ssim += ssim(forecasted_4d, test_img, data_range=2, sigma =sigma_ssim,kernel_size=kr) 
            flux_loss+=flux_mag_loss(forecasted_4d, test_img) 

            num_batches +=1
    avg_weighted_mae = total_weighted_mae / num_batches 
    avg_mae=total_avg_mae/num_batches 
    avg_ssim = total_ssim / num_batches 
    avg_flux_loss=flux_loss/ num_batches 
    return avg_weighted_mae, avg_ssim,avg_mae,avg_flux_loss


#--------------------------------------------------------------------------------------------------
#main.py file 
import argparse 
import json 
import time 
if __name__ == "__main__": 
    
    parser = argparse.ArgumentParser() 
    parser.add_argument("--epochs", type=int, default=50, help="Number of epochs") 
    parser.add_argument("--batchsize", type=int, default=16, help="Batch size") 
    args = parser.parse_args() 
    batch_size = args.batchsize 
    num_epochs = args.epochs 
    #hyperparameters 
    learning_rates = [ 1e-3] 
    mae_ssim_ratios = [100] 
    weight_decays = [ 1e-5 ] 
    dropout_rates = [ 0.2] 
    kernel_size_ssim=[3] 
    scheduler_rates=[0.95] 
    amp_factor_rate=[1000] 
    flux_weight_factor=[0.08]
    grad_weight_factor = [1]
    sigma_val=[0.5]
    histog_weight=[1e-6]
    metrics_summary = {} 
    losses_hist={} 
    for dr in dropout_rates: 
        for ratio in mae_ssim_ratios: 
            for kr in kernel_size_ssim: 
                for sr in scheduler_rates: 
                    for wd in weight_decays:
                        for flux_weight_r in flux_weight_factor:
                            for grad_weight_r in grad_weight_factor:
                                for amp_factor_r in amp_factor_rate:
                                    for sigma_val_iter in sigma_val:
                                        for lrd in learning_rates: 
                                            for hist_r in histog_weight:
                                                start_time = time.time() 
                                                key = f"unet_sigma{sigma_val_iter}_kr={kr}_mae_ssim_ratio={ratio}_dr_{dr}_wd_{wd}_lr={lrd}" 
                                                print(f"--Training for sigma{sigma_val_iter}_dr={dr}_mae_ssim={ratio}_kr_{kr}_sr={sr}_amp_mag={amp_factor_r}_wd={wd}_lr={lrd}_fw{flux_weight_r} started--") 
                                                (trained_model, 
                                                 train_losses_combined, 
                                                 train_losses_weighted_mae, 
                                                 train_losses_ssim, 
                                                 train_losses_avg_mae, 
                                                 train_losses_avg_fluxloss, 
                                                 val_losses_combined, 
                                                 val_losses_weighted_mae, 
                                                 val_losses_ssim, 
                                                 val_losses_avg_mae, 
                                                 val_losses_avg_fluxloss ) = train_loop ( 
                                                    ForecastUNet(), 
                                                    train_loader, 
                                                    val_loader, 
                                                    epochs=num_epochs, 
                                                    sr=sr, 
                                                    lr=lrd, 
                                                    mae_ssim_ratio=ratio, 
                                                    amp_factor=amp_factor_r, 
                                                    ksize=kr, 
                                                    flux_weight=flux_weight_r, 
                                                    grad_weight = grad_weight_r,
                                                    wd=wd, 
                                                    dr=dr,
                                                    sigma_ssim=sigma_val_iter
                                                    ) 
                                                end_time = time.time() 
                                                elapsed_time = end_time - start_time 
                                                print(f"time_taken (mins): {elapsed_time/60:.2f}") #save model weights 
                                                save_path="/mnt/disk3/rawData/Hema_data/Gong_data/ten_min_average/" 
                                                common_file_name=f"emergence_aware_spattnmerged_in32_far4_specloss0.3_arthreshold_cnn_weighted_skiploaded_grad{grad_weight_r}_sigma{sigma_val_iter}_dr={dr}_mae_ssim={ratio}_kr_{kr}_sr={sr}_amp_mag={amp_factor_r}_wd={wd}_lr={lrd}_fw{flux_weight_r}" 
                                                file_name = f"emergence_aware_spattnmerged_in32_far4_specloss0.3_arthreshold_cnn_weighted_skiploaded_grad{grad_weight_r}_sigma{sigma_val_iter}_dr={dr}_mae_ssim={ratio}_kr_{kr}_sr={sr}_amp_mag={amp_factor_r}_wd={wd}_lr={lrd}_fw{flux_weight_r}.pt" 
                                                print(file_name) 
                                                torch.save(trained_model.state_dict(), os.path.join(save_path,"model_weights/", file_name)) 
                                                #save losses with hyperparameter key 
                                                losses_hyperparameters={"train_combined_loss":train_losses_combined, 
                                                                        "train_wi_weight":train_losses_weighted_mae, 
                                                                        "train_ssim":train_losses_ssim, 
                                                                        "train_wo_weight":train_losses_avg_mae,
                                                                        "train_flux_loss":train_losses_avg_fluxloss, 
                                                                        "val_combined_loss":val_losses_combined, 
                                                                        "val_wi_weight":val_losses_weighted_mae, 
                                                                        "val_ssim":val_losses_ssim, 
                                                                        "val_wo_weight":val_losses_avg_mae, 
                                                                        "val_flux_loss":val_losses_avg_fluxloss} 
                                                #dump losses 
                                                losses_file = os.path.join(save_path, "training_loss_curve/", common_file_name + "ar_mag_inputs.pkl") 
                                                with open(losses_file, "wb") as f: 
                                                    pickle.dump(losses_hyperparameters, f) 
                                                #Save metrics with hyperparameter key 
                                                # Evaluate trained model 
                                                avg_weighted_mae, avg_ssim,avg_mae,avg_flux_loss = evaluate_model(trained_model,val_loader,amp_factor_rate=amp_factor_r,kr=kr,sigma_ssim=sigma_val_iter) 
                                                metrics_summary = { "avg_weighted_mae": avg_weighted_mae, "avg_ssim": avg_ssim, "avg_mae":avg_mae,"flux_penalty":avg_flux_loss} 
                                                    #dump losses 
                                                metrics_file = os.path.join(save_path, "metrics/", common_file_name + ".pkl") 
                                                with open(metrics_file, "wb") as f: 
                                                    pickle.dump(metrics_summary, f) 
                                                print(f"time_taken (mins): {elapsed_time/60:.2f}") 
                                                print(f"-------Training for dr={dr}_mae_ssim={ratio}_kr_{kr}_sr={sr}_amp_mag={amp_factor_r}_wd={wd}_lr={lrd}_fw{flux_weight_r} ended-----------")

