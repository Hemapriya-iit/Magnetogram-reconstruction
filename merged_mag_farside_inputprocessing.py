#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Script Name: merged_mag_farside_inputprocessing.py
Script location:  /mnt/disk3/rawData/Hema_data/merged_mag_farside_inputprocessing.py

Description: Preparation of farside inputs for the merged new 10min magnetogram data
Author: Hemapriya
Date: 2025-10-01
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


#load saved data, date and time

with open('/mnt/disk3/rawData/Hema_data/Gong_data/ten_min_average/processed_mag_data.pkl', 'rb') as f:
    mag_results = pickle.load(f)
    loaded_mag_data=mag_results["mag_data"]
    loaded_mag_dates =  mag_results["mag_date"]
    loaded_mag_time = mag_results["mag_time"]
    print(len(loaded_mag_data))
    print(len(loaded_mag_dates))
    print(len(loaded_mag_time))

mag_df_save = pd.DataFrame({
    'mag_date': loaded_mag_dates,
    'mag_time': loaded_mag_time
})

# Save to CSV
#mag_df_save.to_csv('/mnt/disk3/rawData/Hema_data/Gong_data/ten_min_average/loaded_mag_metadata.csv')
mag_df=pd.read_csv("/mnt/disk3/rawData/Hema_data/Gong_data/ten_min_average/loaded_mag_metadata.csv")
print(len(mag_df))
mag_df_sorted = mag_df.sort_values(by="mag_date")
mag_df_sorted['datetime'] = pd.to_datetime(mag_df_sorted['mag_date'] + ' ' + mag_df_sorted['mag_time'],format="%Y/%m/%d %H:%M:%S.%f")
mag_df_sorted['datetime'] = pd.to_datetime(mag_df_sorted['datetime']).dt.floor('H')


#resize the image and normalize it
def resize_normalize_mask(img,v_min=-300, v_max=300,target_size=(128, 128),mask_value=-2):
    
    '''
    1)resizing the image to 128x128 from 512x512
    2)mask the disk- make it unsigned with pixel values normalized to  -1 to1 from (-300,300) and background to -2
    3)|B|<10 gauss is made to zero
    
    '''
    
    tensor = torch.tensor(img, dtype=torch.float32).unsqueeze(0).unsqueeze(0)  # (1,1,H,W)
    resized_tensor = F.interpolate(tensor, size=target_size, mode='bilinear', align_corners=False).squeeze()
    clipped = torch.clamp(resized_tensor, min=v_min, max=v_max)
    #abs_clipped=torch.abs(clipped)
    clipped[(clipped > -10.0) & (clipped < 10.0)] = 0.0
    saturated_img=clipped/300
    
    
    H, W = saturated_img.shape
    y = torch.arange(H).view(H, 1).expand(H, W)
    x = torch.arange(W).view(1, W).expand(H, W)
    cx, cy = W // 2, H // 2
    radius = min(H, W) // 2
    print(radius)

    mask = ((x - cx) ** 2 + (y - cy) ** 2) <= radius ** 2
    masked_img = torch.where(mask, saturated_img, torch.tensor(mask_value, dtype=torch.float32))

    return masked_img.numpy()


#read sunspot file

sunspot_file=pd.read_csv("/mnt/disk3/rawData/Hema_data/SN_d_tot_V2.0.csv")
sunspot_file = sunspot_file.rename(columns={'date': 'day'})
sunspot_file['Date_year'] = pd.to_datetime(sunspot_file[['year', 'month', 'day']])
sunspot_file['DOY'] = sunspot_file['Date_year'].dt.dayofyear
#monthly grouping
sunspot_file['grp_month'] = sunspot_file['Date_year'].dt.to_period('M')

#clean the data
#wherever SSN is -1, replace with 0 and later replace it with average of the month
#take only those vaues that are 1 (1 indicates- definitive, 0 indicates the provisional value)
sunspot_file['SSN']=sunspot_file['SSN'].replace(-1,0)

#monthly average

monthly_avg = sunspot_file[sunspot_file['SSN'] != 0].groupby('grp_month')['SSN'].mean()

#now replace those missign values with monthly average
sunspot_file['SSN'] = sunspot_file.apply(lambda row: monthly_avg.get(row['grp_month'],0) if row['SSN'] == 0 else row['SSN'], axis=1)

sunspot_file1=sunspot_file[['Date_year','SSN']]

#take only from year 2007 to 2024

filtered_sunspot_file = sunspot_file1[(sunspot_file1['Date_year'].dt.year >= 2007) & (sunspot_file1['Date_year'].dt.year <= 2024)]
filtered_sunspot_file1= filtered_sunspot_file.reset_index(drop=True)




#replace googlenet_with images
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def resize_farside_img(farside_batch):
    farside_arr= np.array(farside_batch) 
    farside_torch= torch.from_numpy(farside_arr).float()
    #unsqueeze to get dimension(1,8,200,200)
    
    farside_torch = farside_torch.unsqueeze(0).unsqueeze(0)
    farside_torch_resized = F.interpolate(farside_torch, size=(128,128), mode='bilinear', align_corners=False)
    farside_torch_resized = farside_torch_resized.squeeze(0)
    
    return farside_torch_resized

def create_disk_mask(h=128, w=128, radius=56, device='cpu'): 
    Y, X = torch.meshgrid(torch.arange(h), torch.arange(w)) 
    dist = torch.sqrt((X - w // 2)**2 + (Y - h // 2)**2) 
    mask = (dist <= radius).float() 
    return mask.to(device)
disk_mask = create_disk_mask(h=128, w=128, radius=56, device=device)

def farside_resize_normalize_important_ARs(far_file,radius=56,thresh_ar=-0.13):
    d_farside=fits.open(far_file,ignore_missing_simple=True, verify='fix')
    data_far=d_farside[0].data 
    resized_far=resize_farside_img(data_far )
    resized_far_plot = resized_far.numpy().copy()
    resized_far_plot=resized_far_plot.reshape(128,128)
    disk_mask = create_disk_mask(h=128, w=128, radius=56, device=device)
    mask = disk_mask.cpu().bool()
    resized_far_plot[~mask]=2
    thr = np.where(~mask,2,np.where(resized_far_plot < thresh_ar, resized_far_plot, 0))
    #v_max_far=thr.min()
    #if v_max_far==0:
     #   thr_normalized = thr.copy()
    #else:
     #   thr_normalized=thr/np.abs(v_max_far)
    #thr_normalized[~mask]=2
    return thr

    
def extract_dataset_timestamps_farside(hours):
    if isinstance(hours, int):
        hr = [hours]
    else:
        hr = list(hours)
    mag_df_sorted_hr = mag_df_sorted[mag_df_sorted['datetime'].dt.hour.isin(hr)].copy()
    mag_df_sorted_hr['date_only'] = mag_df_sorted_hr['datetime'].dt.date
    mag_dates = mag_df_sorted_hr['date_only'].drop_duplicates().sort_values().reset_index(drop=True)
    print("Total unique days available:", len(mag_dates))
    
    
    #mag_df_sorted_hr['datetime'] = pd.to_datetime(mag_df_sorted_hr['datetime']).dt.floor('H')
    #mag_dates = mag_df_sorted_hr['datetime'].sort_values().reset_index(drop=True)
    #print("total : ",len(mag_dates))
   
    target_batches = []
    input_batches = []
    split_data_rolwind=[]
    farside_resized=[]
    
    img_indices = []
    ssn_input_batches = [] 
    ssn_forecast_batches = []
    expected_dates_set=[]
    
    filtered_sunspot_file1['Date_year'] = pd.to_datetime(filtered_sunspot_file1['Date_year']).dt.date
    
    start_date_input = mag_dates.min()
    end_date_input = mag_dates.max()
    full_range = pd.date_range(start=start_date_input, end=end_date_input, freq='D').date
    mag_date_set = set(mag_dates)


    for date_range in range(len(full_range) - 36 + 1):
        expected_dates = full_range[date_range:date_range+36]
        input_dates = expected_dates[:32]
        forecast_dates = expected_dates[32:]
        #print(forecast_dates)
        
        if all(f in mag_date_set for f in expected_dates):
            

            #check all farside maps are present
            input_dates_set = set(input_dates)
            input_batch_df = mag_df_sorted_hr[mag_df_sorted_hr['date_only'].isin(input_dates_set)].sort_values(by='datetime')
                
            set_indx_in = input_batch_df.index
            required_files = []
            for farside_date in set_indx_in[-8:]:
                date_str = pd.to_datetime(loaded_mag_dates[farside_date])
                date_fmt = date_str.strftime("%Y%m%d")

                file_0000 = f"mrfqo{date_fmt}t0000.fits"
                #file_1200 = f"mrfqo{date_fmt}t1200.fits"
                

                direc_00 = f"/mnt/disk3/rawData/Hema_data/Gong_data/farsideall/{file_0000}"
                #d_farside_00 = fits.open(direc_00, ignore_missing_simple=True, verify='fix')
                required_files.append(direc_00)
                #direc_12 = f"/mnt/disk3/rawData/Hema_data/Gong_data/farsideall/{file_1200}"
                #d_farside_12 = fits.open(direc_12, ignore_missing_simple=True, verify='fix')
                
                #required_files.append(direc_12)
                

            # Find missing files
            missing_files = [f for f in required_files if not os.path.exists(f)]

            if len(missing_files) == 0:
                farside_timestamps = []
                farside_map = []

                for i in required_files:
                    ''''
                
                    d_farside = fits.open(i, ignore_missing_simple=True, verify='fix')
                    timestamp_farside = f"{i[55:59]}-{i[59:61]}-{i[61:63]} {i[64:66]}:00"
                    farside_map_mask = d_farside[0].data < -0.06
                    farside_map_real = np.abs(d_farside[0].data * farside_map_mask)
                    arr1=farside_map_real/0.20
                    arr1[arr1 > 1] = 2
                    '''
                    timestamp_farside = f"{i[55:59]}-{i[59:61]}-{i[61:63]} {i[64:66]}:00"
                    
                    arr1=farside_resize_normalize_important_ARs(i,radius=56,thresh_ar=-0.13)
                    farside_map.append((arr1))
                    farside_timestamps.append(timestamp_farside)
                
                #resizing
                #farside_torch_resized = resize_farside_img(farside_map)

                #print(len(farside_torch_resized)," All farside files found, processing done.")
                
                ###------------------------------------get input batches-------------------------------------##       

                ##ssn values
                
                input_imgs = []
                ssn_input_value = []
                
                for ssn_dt in input_dates:
                    ssn_input_row = filtered_sunspot_file1[filtered_sunspot_file1['Date_year'] == ssn_dt]
                    if not ssn_input_row.empty:
                        ssn_input_value.append(ssn_input_row.iloc[0]['SSN'])
                    else:
                        ssn_input_value.append(-1)
                #print(np.array(ssn_input_value).shape)
                for img_inpt_index in input_batch_df.index:
                    img_inpt_resized = resize_normalize_mask(np.array(loaded_mag_data[img_inpt_index]))
                    input_imgs.append(np.array(img_inpt_resized)) #check [1, 128, 128]
                #print(np.array(input_imgs).shape)


                
                ###----get forecast batches-------## 
                
                forecast_dates_set = set(forecast_dates)
                forecast_batch_df = mag_df_sorted_hr[mag_df_sorted_hr['date_only'].isin(forecast_dates)].sort_values(by='datetime')
                
                forecast_batch = []
                ssn_forecast_value = []
                
                for ssn_dt in forecast_dates:
                    ssn_target_row = filtered_sunspot_file1[filtered_sunspot_file1['Date_year'] == ssn_dt]
                    if not ssn_target_row.empty:
                        ssn_forecast_value.append(ssn_target_row.iloc[0]['SSN'])
                    else:
                        ssn_forecast_value.append(-1)
                #print(np.array(ssn_forecast_value).shape)
                for img_index in forecast_batch_df.index:
                    img_resized = resize_normalize_mask(np.array(loaded_mag_data[img_index]))
                    forecast_batch.append(np.array(img_resized)) #check [1, 128, 128]
                #print(np.array(forecast_batch).shape)
                
                 ###----get traintest val batches-------## 
                    
                    
                split_batch = forecast_batch_df.iloc[0]['datetime']
                if split_batch.year <2019:
                    if 1 <= split_batch.month <= 8:
                        split_data_rolwind.append('Train')
                    elif 9 <= split_batch.month <= 12:
                        split_data_rolwind.append('Val')
                else:
                    split_data_rolwind.append('Test') 
               
                #append input and target images
                '''
                input_batches.append(input_imgs)
                target_batches.append(forecast_batch) 
                ssn_input_batches.append(np.mean(ssn_input_value))
                ssn_forecast_batches.append(np.mean(ssn_forecast_value))
            '''
                

                #append farside images
                farside_resized.append(farside_map)
                #print(np.array(farside_resized).shape)
                expected_dates_set.append(expected_dates)
                
            else:
                print(f"missing file and skipping remaining....")
    return np.array(farside_resized)
                
  #  return np.array(input_batches), np.array(target_batches), split_data_rolwind, np.array(ssn_input_batches),np.array(ssn_forecast_batches),np.array(farside_resized),expected_dates_set



#convert to tensor before saving
def save_tensor_from_batch(batch_data, filename, dtype=torch.float32):
        if isinstance(batch_data[0], torch.Tensor):
            tensor = torch.stack(batch_data).to(dtype)
        else: 
            inpt_arry = np.array(batch_data, dtype=np.float32) 
            tensor = torch.tensor(inpt_arry, dtype=torch.float32)
        torch.save(tensor, filename)

#----------------------------------------------------------------------------------------------------#

#input_batch_00, target_batch_00,split_data_rolwind_00,ssn_input_00,ssn_target_00,farside_resized_00,expected_dates_set_00 =  extract_dataset_timestamps_farside(0) 
#print(len(input_batch_00),len(target_batch_00),len(farside_resized_00))
farside_resized_00 = extract_dataset_timestamps_farside(0) 
save_tensor_from_batch(farside_resized_00, '/mnt/disk3/rawData/Hema_data/Gong_data/ten_min_average/farside_data_00hr_farside_norm_ar_threshold_unsigned.pt')
'''
save_tensor_from_batch(input_batch_00, '/mnt/disk3/rawData/Hema_data/Gong_data/ten_min_average/farside_input_data8_00hr_ar_threshold_ten_min.pt')
save_tensor_from_batch(target_batch_00, '/mnt/disk3/rawData/Hema_data/Gong_data/ten_min_average/farside_target_data8_00hr_ar_threshold_ten_min.pt')

del input_batch_00, target_batch_00,farside_resized_00
'''
#----------------------------------------------------------------------------------------------------#
#input_batch_06, target_batch_06,split_data_rolwind_06,ssn_input_06,ssn_target_06,farside_resized_06,expected_dates_set_06 = extract_dataset_timestamps_farside([5,6])
#print(len(input_batch_06),len(target_batch_06),len(farside_resized_06))

farside_resized_06 = extract_dataset_timestamps_farside([5,6])
save_tensor_from_batch(farside_resized_06, '/mnt/disk3/rawData/Hema_data/Gong_data/ten_min_average/farside_data_06hr_farside_norm_ar_threshold_unsigned.pt')
'''
save_tensor_from_batch(input_batch_06, '/mnt/disk3/rawData/Hema_data/Gong_data/ten_min_average/farside_input_data8_06hr_ar_threshold_ten_min.pt')
save_tensor_from_batch(target_batch_06, '/mnt/disk3/rawData/Hema_data/Gong_data/ten_min_average/farside_target_data8_06hr_ar_threshold_ten_min.pt')

del input_batch_06, target_batch_06,farside_resized_06
'''
#----------------------------------------------------------------------------------------------------#
#input_batch_12, target_batch_12,split_data_rolwind_12,ssn_input_12,ssn_target_12,farside_resized_12,expected_dates_set_12 = extract_dataset_timestamps_farside([11,12])
#print(len(input_batch_12),len(target_batch_12),len(farside_resized_12))

farside_resized_12= extract_dataset_timestamps_farside([11,12])
save_tensor_from_batch(farside_resized_12, '/mnt/disk3/rawData/Hema_data/Gong_data/ten_min_average/farside_data8_12hr_farside_norm_ar_threshold_unsigned.pt')
''''
save_tensor_from_batch(input_batch_12, '/mnt/disk3/rawData/Hema_data/Gong_data/ten_min_average/farside_input_data8_12hr_ar_threshold_ten_min.pt')
save_tensor_from_batch(target_batch_12, '/mnt/disk3/rawData/Hema_data/Gong_data/ten_min_average/farside_target_data8_12hr_ar_threshold_ten_min.pt')

del input_batch_12, target_batch_12,farside_resized_12
'''
#----------------------------------------------------------------------------------------------------#
#input_batch_18, target_batch_18,split_data_rolwind_18,ssn_input_18,ssn_target_18,farside_resized_18,expected_dates_set_18 = extract_dataset_timestamps_farside([17,18])
#print(len(input_batch_18),len(target_batch_18),len(farside_resized_18))

farside_resized_18= extract_dataset_timestamps_farside([17,18])
save_tensor_from_batch(farside_resized_18, '/mnt/disk3/rawData/Hema_data/Gong_data/ten_min_average/farside_data_18hr_farside_norm_ar_threshold_unsigned.pt')

'''
save_tensor_from_batch(input_batch_18, '/mnt/disk3/rawData/Hema_data/Gong_data/ten_min_average/farside_input_data8_18hr_ar_threshold_ten_min.pt')
save_tensor_from_batch(target_batch_18, '/mnt/disk3/rawData/Hema_data/Gong_data/ten_min_average/farside_target_data8_18hr_ar_threshold_ten_min.pt')

#----------------------------------------------------------------------------------------------------#

#save the dates to a file
with open('/mnt/disk3/rawData/Hema_data/Gong_data/ten_min_average/expected_date8_00hr_ar_ten_min_00.pkl', 'wb') as f:
    pickle.dump(expected_dates_set_00,f) 
with open('/mnt/disk3/rawData/Hema_data/Gong_data/ten_min_average/expected_date8_06hr_ar_ten_min_06.pkl', 'wb') as f:
    pickle.dump(expected_dates_set_06,f) 
with open('/mnt/disk3/rawData/Hema_data/Gong_data/ten_min_average/expected_date8_12hr_ar_ten_min_12.pkl', 'wb') as f:
    pickle.dump(expected_dates_set_12,f) 
with open('/mnt/disk3/rawData/Hema_data/Gong_data/ten_min_average/expected_date8_18hr_ar_ten_min_18.pkl', 'wb') as f:
    pickle.dump(expected_dates_set_18,f) 

#----------------------------------------------------------------------------------------------------#
#pickle dump split information (train, val,test) data
with open('/mnt/disk3/rawData/Hema_data/Gong_data/ten_min_average/farside8_split_data_rolwind_00hr_ar_ten_min.pkl', 'wb') as f:
    pickle.dump(split_data_rolwind_00,f) 
with open('/mnt/disk3/rawData/Hema_data/Gong_data/ten_min_average/farside8_split_data_rolwind_06hr_ar_ten_min.pkl', 'wb') as f:
    pickle.dump(split_data_rolwind_06,f) 
with open('/mnt/disk3/rawData/Hema_data/Gong_data/ten_min_average/farside8_split_data_rolwind_12hr_ar_ten_min.pkl', 'wb') as f:
    pickle.dump(split_data_rolwind_12,f)
with open('/mnt/disk3/rawData/Hema_data/Gong_data/ten_min_average/farside8_split_data_rolwind_18hr_ar_ten_min.pkl', 'wb') as f:
    pickle.dump(split_data_rolwind_18,f)
    

#----------------------------------------------------------------------------------------------------# 
#save ssn data

ssn_input_total=np.hstack([ssn_input_00, ssn_input_06, ssn_input_12, ssn_input_18])
ssn_target_total=np.hstack([ssn_target_00, ssn_target_06, ssn_target_12, ssn_target_18])
    
with open('/mnt/disk3/rawData/Hema_data/Gong_data/ten_min_average/farside8_ssn_input_ar_data.pkl', 'wb') as f:
    pickle.dump(ssn_input_total,f)
with open('/mnt/disk3/rawData/Hema_data/Gong_data/ten_min_average/farside8_ssn_target_ar_data.pkl', 'wb') as f:
    pickle.dump(ssn_target_total,f)
    
'''


