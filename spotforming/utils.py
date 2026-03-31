import numpy as np
from scipy.io import wavfile
import matplotlib.pyplot as plt
from scipy import signal
import mpl_toolkits.mplot3d.axes3d as ax3d
# import torch
from scipy.special import sph_harm,hankel1,spherical_jn,spherical_yn
import numpy as np
import matplotlib.pyplot as plt
import pyroomacoustics as pra
import scipy
from scipy.io import wavfile
import librosa
from pyroomacoustics.directivities import (
    DirectivityPattern,
    DirectionVector,
    CardioidFamily,
)
import matplotlib.animation as animation
# device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
import random
import os
import glob
from IPython.display import Audio
from tqdm import tqdm


def to_spikes(spike_times,spike_coeffs,sig_len,room_fs,mode='time indices'):
    if(mode=='time indices'): #time values 0,0.1,0.2
        n = np.arange(0,sig_len)
        sig = np.zeros((len(spike_times),sig_len))
        for i in range(len(spike_times)):
            sig[i] =  spike_coeffs[i]*np.sinc(n-spike_times[i]*room_fs)
    elif(mode=='sample indices'): #sample values 0,1,2,3
        n = np.arange(0,sig_len)
        sig = np.zeros((len(spike_times),sig_len))
        for i in range(len(spike_times)):
            sig = spike_coeffs[i]*np.sinc(n-spike_times[i])
    return sig
    # plt.plot(rir_at_train[0][:int(max(spike_times)*room_fs)+10])     
    # plt.plot(sig,alpha=0.4)

def reconstruct_ir(image_sources,train_mic_loc,sig_len,room_fs):
    frac_delay_length =  81
    c = 343
    n_img_srcs = image_sources.shape[1]
    n_training_mics = train_mic_loc.shape[1]

    reconstructed_ir = np.zeros((n_training_mics,sig_len))
    for i in range(n_img_srcs):
        d = (np.sum((train_mic_loc-image_sources[:,i][:,np.newaxis])**2,axis=0)**0.5)
        t = d/c #+ (frac_delay_length//2)/room_fs
        reconstructed_ir = reconstructed_ir + to_spikes(t,1/(d+1e-6),sig_len,room_fs)
    return reconstructed_ir

def TOA_extract(rir_data,room_fs,n_spikes):
    # n_spike/s = 100
    train_spike_indices = []
    train_spike_coeffs = []
    n_training_mics = rir_data.shape[0]
    for i in range(n_training_mics):
        train_spike_indices.append(np.argsort(np.abs(rir_data[i]))[-n_spikes:]/room_fs)
        train_spike_coeffs.append(np.sort(np.abs(rir_data[i]))[-n_spikes:])
    train_spike_indices = np.array(train_spike_indices)
    train_spike_coeffs = np.array(train_spike_coeffs)
    return train_spike_indices,train_spike_coeffs

def NMSE(p_est,p_true):
    return 20*np.log10( np.sum(np.abs(p_est-p_true))/np.sum(np.abs(p_true)) )


def trim_rir(inp_sig,sig_len,pad=0):
    out = []
    for i in range(inp_sig.shape[0]):
        if(len(inp_sig[i][:])<sig_len):
            sig = np.pad(inp_sig[i][:],(0,sig_len-len(inp_sig[i][:])), 'constant', constant_values=(0, 0))
        else:
            sig = inp_sig[i][:sig_len]

        if(pad==0):
            sig = sig
        if(pad>0):
            sig = np.pad(sig,(pad,pad), 'constant', constant_values=(0, 0))
        out.append(sig)
    out = np.array(out)
    return out
#cartesian to spherical (compareed to eigen mic)
def cartesian_to_spherical(target_location,ref_location):
    ref_origin = np.array(ref_location)[np.newaxis,:]
    radius = np.linalg.norm(target_location.T-ref_origin,axis=1)
    d = (target_location.T-ref_origin)
    theta = np.arccos(d[:,2]/radius)
    phi = np.arctan2(d[:,1],d[:,0])
    phi[phi<0] = phi[phi<0]+2*np.pi
    # x = radius*np.sin(theta)*np.cos(phi)+ref_origin[0,0]
    # y = radius*np.sin(theta)*np.sin(phi)+ref_origin[0,1]
    # z = radius*np.cos(theta)+ref_origin[0,2]
    # fig = plt.figure()
    # ax = fig.add_subplot(111, projection='3d')
    # ax.scatter(x, y, z)
    # plt.show()

    # fig = plt.figure()
    # ax = fig.add_subplot(111, projection='3d')
    # ax.scatter(target_mic_loc[0], target_mic_loc[1], target_mic_loc[2])
    # plt.show()
    return radius, theta,phi


def fibonacci_sphere_grid(r,num_points,off_set):
    gr = (1 + np.sqrt(5))/2
    i = np.arange(0,num_points)
    x = (i/gr)%1
    y = (i/(num_points-1))

    phi = 2*np.pi*x
    theta = np.arccos(1-2*y)

    x = r*np.cos(phi)*np.sin(theta)+off_set[0]
    y = r*np.sin(phi)*np.sin(theta)+off_set[1]
    z = r*np.cos(theta)+off_set[2]

    # fig = plt.figure()
    # ax = fig.add_subplot(111, projection='3d')
    # ax.scatter(x, y, z)
    # plt.show()

    cartesian = np.concatenate((x[np.newaxis,:],y[np.newaxis,:],z[np.newaxis,:]), axis=0)
    return cartesian, r, theta, phi

def equiangular_spherical_grid(radius, num_latitude, num_longitude, off_set):
    # radius = np.linspace(1, 10, radius_lvls)
    theta = np.linspace(0, np.pi, num_longitude)
    phi = np.linspace(0, 2*np.pi, num_latitude)

    cartesian = []
    spherical = []
    for i in range(1,num_longitude-1):
        for j in range(num_latitude):
            x = radius * np.cos(phi[j]) * np.sin(theta[i]) + off_set[0]
            y = radius * np.sin(phi[j]) * np.sin(theta[i]) + off_set[1]
            z = radius * np.cos(theta[i]) + off_set[2]
            cartesian.append([x,y,z])
            spherical.append([radius,theta[i],phi[j]])
    cartesian, spherical = np.array(cartesian).T, np.array(spherical).T
    fig = plt.figure()
    ax = fig.add_subplot(111, projection='3d')
    ax.scatter(cartesian[0], cartesian[1], cartesian[2])
    plt.show()
    return cartesian, spherical

def random_points_in_space(r_limit_1,r_limit_2,n,off_set):
    r = np.random.uniform(r_limit_1,r_limit_2,n)
    theta = np.random.uniform(0,np.pi,n)
    phi = np.random.uniform(0,np.pi*2,n)

    x = r*np.cos(phi)*np.sin(theta)+off_set[0]
    y = r*np.sin(phi)*np.sin(theta)+off_set[1]
    z = r*np.cos(theta)+off_set[2]

    fig = plt.figure()
    ax = fig.add_subplot(111, projection='3d')
    ax.scatter(x, y, z)
    plt.show()

    cartesian = np.unique(np.concatenate((x[np.newaxis,:],y[np.newaxis,:],z[np.newaxis,:]), axis=0),axis=1)
    return cartesian, r, theta, phi


def process_audio(audio,trim,sr, target_sr): 
    #taking only single channel since pyroom scoustics only allow single channel
    if(audio.ndim==2):
        if(audio.shape[0]>audio.shape[1]):
            audio = audio[:,0]
        elif(audio.shape[0]<audio.shape[1]):
            audio = audio[0,:]

    if(audio.dtype=='int16'):
        audio = audio.astype(float)/np.iinfo(np.int16).max  
    #if resampling_frequency<=0, no resampling occurs. 
    if(sr!=target_sr):
        audio = librosa.resample(audio.astype('float'), orig_sr=sr, target_sr=target_sr)

    #if split<=0 there is no trimming the audio.
    if(trim>0 and len(audio)>trim):
        start_time = np.random.randint(audio.shape[0]-trim)
        audio = audio[start_time:start_time+trim]

    
    return audio

def ThreeD_grid_of_mic_location(x_lims,y_lims,z_lims,x_n_mics,y_n_mics,z_n_mics):
    # Create a grid of points in 3D space
    xx = np.linspace(x_lims[0], x_lims[1], x_n_mics)
    yy = np.linspace(y_lims[0], y_lims[1], y_n_mics)
    zz = np.linspace(z_lims[0], z_lims[1], z_n_mics)
    X, Y, Z = np.meshgrid(xx, yy, zz)
    locs = np.concatenate((X[:,:,:, np.newaxis],Y[:,:,:, np.newaxis],Z[:,:,:, np.newaxis]),axis=3)
    locs = np.transpose(np.reshape(locs,(-1,3)),(1,0))
    return locs,X,Y,Z

def MA(signal,window,hop):
    frames = np.floor(len(signal)/hop).astype(int)
    average = []
    for i in range(frames):
        x = signal[i*hop:i*hop+window]
        energy = np.sum(x**2)
        average.append(energy)
    return average
#2 open dual radius spheres
#best alpha = r1/r2 is given by 1+2*pi/N which in our case gives 1.785. If I choose r1=1.2495 then r2 = 0.7

def sph_coeffs(x,r,phi,theta,sig_len,room_fs,eig_mic_type = 'rigid'):
    est_sf = []

    #B. Rafaely, Fundamentals of Spherical Array Processing, Springer Topics page 85
    Fs = room_fs
    c = 343
    n_ref = x.shape[0]
    # Q = n_ref < (N+1)**2 then the maximum possible N
    N = int((n_ref)**0.5-1)

    sig_fft = np.fft.rfft(x,n=sig_len,axis=1)
    w = np.fft.rfftfreq(sig_len,1/Fs)
    k = 2*np.pi*w/c


    #calculating Ynm with propagator term for rigid sphere
    order = N
    Yn_m = []

    rr = np.ones(n_ref)*r

    kr = np.einsum('...k,Q->...kQ',k,rr) # a is radius of extrapolating location
    ka = kr
    Yn_m = []

    phi_ang = phi
    theta_ang = theta
    for n in range(order):  

        if(eig_mic_type=='open'):
            #open sphere
            bn = (spherical_jn(n,ka)/spherical_jn(n,kr)) 
        elif(eig_mic_type=='rigid'):
            #rigid_sphere
            bn = (spherical_jn(n,ka)-spherical_jn(n,kr,derivative=True)*(spherical_jn(n,ka)-1j*spherical_yn(n,ka))/(spherical_jn(n,kr,derivative=True)-1j*spherical_yn(n,kr,derivative=True)))*(4*np.pi*(1j)**n)
        elif(eig_mic_type=='cardiod'):
            #cardiod sphere
            bn = (spherical_jn(n,ka)-spherical_jn(n,ka,derivative=True))*(4*np.pi*(1j)**n) 
        
        
        bn[np.isnan(bn)] = 0
        for m in range(-n,n+1):

            Y = sph_harm(m, n, phi_ang, theta_ang)          
            Y = (np.einsum('...kQ,Q->...kQ',bn,Y))
            Yn_m.append(Y)
    Yn_m = np.array(Yn_m)
    Yn_m = np.transpose(Yn_m,(1,0,2))


    cn_m = []
    for i in range(len(k)):
        
        # cc = np.matmul(np.matmul(sig_fft[:,i],Yn_m[i].T),np.linalg.inv(np.matmul(Yn_m[i],Yn_m[i].T)+1))
        # cc = np.matmul(np.matmul(np.linalg.inv(np.matmul(np.conjugate(Yn_m[i]),Yn_m[i].T)+np.eye(order**2)*1e-12),np.conjugate(Yn_m[i])),sig_fft[:,i])
        cc = np.linalg.lstsq(np.conjugate(Yn_m[i].T),sig_fft[:,i])[0]

        cn_m.append(cc)
    cn_m = np.array(cn_m)

    print('order - ',N)
    return cn_m, N


def sph_reconstruct(n_target,r,Fs,sig_len,r_hat,phi_hat,theta_hat,order,cn_m,eig_mic_type='rigid'):
    c = 343
    w = np.fft.rfftfreq(sig_len,1/Fs)
    k = 2*np.pi*w/c
    rr = np.ones(n_target)*r  
    kr = np.einsum('...k,Q->...kQ',k,rr)


    ka = np.einsum('...k,Q->...kQ',k,r_hat) # a is radius of extrapolating location


    phi_ang = phi_hat
    theta_ang = theta_hat
    Prn_m = []
    for n in range(order):  
        if(eig_mic_type=='open'):
            #open sphere
            bn = (spherical_jn(n,ka)/spherical_jn(n,kr)) 
        elif(eig_mic_type=='rigid'):
            #rigid_sphere
            bn = (spherical_jn(n,ka)-spherical_jn(n,kr,derivative=True)*(spherical_jn(n,ka)-1j*spherical_yn(n,ka))/(spherical_jn(n,kr,derivative=True)-1j*spherical_yn(n,kr,derivative=True)))*(4*np.pi*(1j)**n)
        elif(eig_mic_type=='cardiod'):
            #cardiod sphere
            bn = (spherical_jn(n,ka)-spherical_jn(n,ka,derivative=True))*(4*np.pi*(1j)**n) 
        
        bn[np.isnan(bn)] = 0
        for m in range(-n,n+1):

            Y = sph_harm(m, n, phi_ang, theta_ang)          
            Y = (np.einsum('...kQ,Q->...kQ',bn,Y))
            Prn_m.append(Y)
    Prn_m = np.array(Prn_m)
    Prn_m = np.transpose(Prn_m,(1,0,2))

    reconstructed_IR = []
    for i in range(len(k)):
        ir = np.matmul(cn_m[i],Prn_m[i])
        reconstructed_IR.append(ir)

    reconstructed_IR = np.array(reconstructed_IR)
    reconstructed_IR = np.fft.irfft(reconstructed_IR, axis=0)

    return reconstructed_IR

def gradiant(a_k,pw_sig_fft,B,s,k):
    # a_k = np.zeros((len(k),s),dtype=complex)
    Da_k = np.zeros(a_k.shape,dtype=complex)
    err = pw_sig_fft - np.einsum('ijk,ik->ji', B, a_k)
    for i in range(len(k)):
        for j in range(s):
            Da_k[i,j]=-err[:,i]@np.conjugate(B[i,:,j])
    return Da_k,np.sum(np.abs(err))

def prox(a_k,lr,s):
    lmda = 100
    for i in range(s):
        temp = (1-lr*lmda/np.linalg.norm(a_k[:,i],ord=2))
        a_k[:,i] = np.where(temp<0,0,temp)*a_k[:,i]
    return a_k


def PWD(rir_at_pw_mics,grid_center,pw_mic_loc,pad_len,G_length,room_fs,s):
    pw_sig = []
    for i in range(rir_at_pw_mics.shape[0]):
        if(rir_at_pw_mics[i][:G_length].shape[0]==G_length):
            pw_sig.append(rir_at_pw_mics[i][:G_length])
        else:
            pw_sig.append(np.pad(rir_at_pw_mics[i],(0,G_length-len(rir_at_pw_mics[i])),constant_values=0))
    pw_sig  = np.array(pw_sig)

    
    pw_sig = np.pad(pw_sig,((0,0),(pad_len,pad_len)),constant_values=0)
    # start_index = np.random.randint(0,sig.shape[1]-len_sig-1)

    # Candidate plane wave directions
    # s = 700 # number of candidate plane wave directons
    y_hat_s,_,theta_s,phi_s = fibonacci_sphere_grid(1,s,grid_center)
    y_hat_s = y_hat_s-np.array(grid_center)[:,np.newaxis]

    c = 343 #room.c
    pw_sig_fft = np.fft.rfft(pw_sig,axis=1)
    # mn = np.mean(pw_sig_fft,axis=0)
    # vr = np.var(pw_sig_fft,axis=0)
    # pw_sig_fft = (pw_sig_fft-mn)/vr
    w = np.fft.rfftfreq(G_length+2*pad_len,1/room_fs)
    k = 2*np.pi*w/c


    B = []
    for i in range(len(k)):
        yx = np.dot(pw_mic_loc.T,y_hat_s)
        bb = np.exp(-1j*k[i]*yx)
        B.append(bb)
    B = np.array(B)

    lr  = 1e-4

    a_k = np.zeros((len(k),s),dtype=complex)
    Err = [400000]
    for i in range(700):
        Da_k,err = gradiant(a_k,pw_sig_fft,B,s,k)
        if(err<Err[-1]):
            pass
        else:
            lr = lr/2#(i*1e-4+1)
        if(i>11):
            if(Err[-10]-err<1e-2):
                break
        a_k = a_k - lr*Da_k
        a_k = prox(a_k,lr,s)
        Err.append(err)
        print(err)

    print(B.shape)
    print(pw_sig_fft.shape)
    print(a_k.shape)
    plt.plot(Err)
    plt.show()
    plt.imshow(np.abs(a_k))
    plt.show()
    plt.imshow(np.imag(a_k))
    plt.show()
    plt.imshow(np.real(a_k))
    plt.show()
    return a_k,y_hat_s,k

def PWreconstruct(a_k,mic_positions,y_hat_s,k):

    B_target = []
    # mic_positions = ear1.T

    for i in range(len(k)):
        yx = np.dot(mic_positions,y_hat_s)
        bb = np.exp(-1j*k[i]*yx)
        B_target.append(bb)
    B_target = np.array(B_target)

    pw_est = np.einsum('ijk,ik->ji', B_target, a_k)
    return pw_est



def STFT(x,window_size,hop_size,zero_padding,analysis_window,Fs):
    # window_size = 32
    # hop_size = 1#int(window_size*0.25)
    # zero_padding =100
    # analysis_window = 'hann'

    # spectrogram,time,freq,shift = STFT(rir_at_train[0],window_size,hop_size,zero_padding,analysis_window,room_fs)
    # print('With zero padding off')
    # plot_spectrogram(spectrogram,time,freq,shift)

    x = np.pad(x,(int(window_size),int(window_size)))
    N = len(x)
    chnks = int(np.ceil((N-(window_size-hop_size))/hop_size))
    if((chnks-1)*hop_size+window_size>N):
        # print('pad',N,int(chnks-1)*hop_size+window_size-N)
        x=np.pad(x,(0,int(chnks-1)*hop_size+window_size-N))

        N = len(x)
        chnks = int((N-(window_size-hop_size))/hop_size)

    if(analysis_window == 'rectangular'):
        window = np.ones(window_size)
    elif(analysis_window == 'hann'):
        window = np.hanning(window_size)
    elif(analysis_window == 'hamming'):
        window = np.hamming(window_size)

    COLA = window

    for i in range(7):
        COLA = np.concatenate((COLA[:-window_size+hop_size],COLA[-window_size+hop_size:]+window[:window_size-hop_size],window[window_size-hop_size:]),axis=0)
    
    COLA_norm = np.mean(COLA[3*hop_size:-3*hop_size])
    window = window/COLA_norm
    
    time = [0]
    spectrogram = np.zeros( ( int(np.floor((window_size+zero_padding)/2)+1) ,chnks) ,dtype='complex')
    for i in range(chnks):
        frame = x[i*hop_size:i*hop_size+window_size]
        
        frame = frame*window
        
        # frame = np.pad(frame,(0,int(zero_padding)))
        if(zero_padding%2==0):
            frame = np.pad(frame,(int(zero_padding/2),int(zero_padding/2)))
        elif(zero_padding%2==1):
            frame = np.pad(frame,(int(zero_padding/2),int(zero_padding/2)+1))

        fft_Frame = np.fft.rfft(frame)
        spectrogram[:,i] = fft_Frame
        time.append((i+1)*hop_size/Fs)
    time = np.array(time)
    freq = np.arange(0,len(fft_Frame)+1,1)*Fs/len(frame)

    shift= int(window_size/hop_size) #in first line we zero pad the front and back of the signal. This shift is calcullated to fix the time axis which is changed by the introduction of zeros  
    return spectrogram,time,freq,shift


def forward(a):
    f = 2595*np.log10(1+a/700)
    return f


def inverse(a):
    f = 700*(10**(a/2595)-1)
    return f
    
#plot spectrogram
def plot_spectrogram(spectrogram,time,freq,shift,thresh=1,log=True,mel=True):

    #because of the extra zero padding in the begining
    
    spectrogram = spectrogram[:,shift:]
    time = time[:-shift]
    
    if(log):
        fig, ax = plt.subplots()
        spectrogram_plot = ax.pcolormesh(time,freq,np.log(np.abs(spectrogram)+thresh), cmap='viridis')
        plt.colorbar(spectrogram_plot)  # Add a colorbar for reference

        # Set labels and title
        plt.xlabel('seconds')
        plt.ylabel('Hz')
        if(mel):
            ax.set_yscale('function', functions=(forward, inverse))
        plt.title('Spectrogram')

        # Show the plot
        plt.show()
    else:
        fig, ax = plt.subplots()
        spectrogram_plot = ax.pcolormesh(time,freq,np.abs(spectrogram), cmap='viridis')
        plt.colorbar(spectrogram_plot)  # Add a colorbar for reference

        # Set labels and title
        plt.xlabel('seconds')
        plt.ylabel('Hz')
        plt.title('Spectrogram')

        # Show the plot
        plt.show()
    

def iSTFT(spectrogram,window_size,hop_size,zero_padding,Fs,synthesis_window,window=False):
    n_freq_bins = spectrogram.shape[0]
    n_time_bins = spectrogram.shape[1]
    reconstructed_signal = np.zeros(window_size+zero_padding-hop_size)

    for i in range(n_time_bins):
        frame = np.fft.irfft(spectrogram[:,i])
        N = len(frame)
        
        if(window):
            if(synthesis_window == 'rectangular'):
                window = np.ones(N)
            elif(synthesis_window == 'hann'):
                window = np.hanning(N)
            elif(synthesis_window == 'hamming'):
                window = np.hamming(N)

            COLA_norm  =  np.mean(np.sort(np.concatenate((window[:hop_size],window[hop_size:]+window[:-hop_size]),axis=0))[-(N-hop_size):] )   
            frame = frame*window/COLA_norm
        
        reconstructed_signal = np.concatenate((reconstructed_signal[:-N+hop_size],reconstructed_signal[-N+hop_size:]+frame[:N-hop_size],frame[N-hop_size:]),axis=0)
        
    return reconstructed_signal[window_size+int(zero_padding/2):-window_size-zero_padding-int(window_size/hop_size)]


def FxLms(nsrc_to_eig_mics,nsrc_to_ref_mics,csrc_to_eig_mics,csrc_to_ref_mics,primary_src_signal,N_r,N_s,N_p,N_e,N_t,Fs,lr,beta):
    # #prepare primary sources
# primary_src_signal = np.zeros((N_p,iter))
# delays = [0,0]
# white_noise = np.random.normal(0, 1, len(t))
# signals = [white_noise]
# for i in range(N_p):
#     primary_src_signal[i][delays[i]:delays[i]+len(signals[i])]=primary_src_signal[i][delays[i]:delays[i]+len(signals[i])]+signals[i]
# rirs = np.array(room.rir, dtype=object)

# nsrc_to_eig_mics = np.array([H_rir_at_ear1[testset[chosed_scenario]],H_rir_at_ear2[testset[chosed_scenario]]],dtype=object) # Noise source to error mics rir
# nsrc_to_ref_mics = H_rir_at_ref  #noise source to ref mics rir
# # nsrc_to_trgt_mics = rirs[n_pw_mics+n_ref_mics:,0] # shape= number of points/mics, number of sources, signal


# csrc_to_eig_mics = np.array([[G1_rir_at_ear1[testset[chosed_scenario]],G2_rir_at_ear1[testset[chosed_scenario]],G3_rir_at_ear1[testset[chosed_scenario]]],[G1_rir_at_ear2[testset[chosed_scenario]],G2_rir_at_ear2[testset[chosed_scenario]],G3_rir_at_ear2[testset[chosed_scenario]]]],dtype=object) # control source to error mics
# csrc_to_ref_mics = rirs[ear1.shape[1]+ear2.shape[1]:,1:]  #co ntrol source to reference mics

#fx lms algorithm
# N_r = n_ref_mics #number of refernce microphones, but in this case we've chosen the source it self
# N_s = n_cntrl_srcs #number of secondary sources
# N_p = n_noise_srcs #number of primary sources
# N_e = 2 #number of error microphones
# N_t = 800 #number of filter taps

# Fs=room_fs
# lr = 2e-7#1e-4
# beta = 1e-12#10
    W = np.zeros((N_s,N_r,N_t))

    mx = int(len(nsrc_to_eig_mics[0])*3)
    ref_mic_signals = np.zeros((N_r,iter+mx))

    err_mic_signals = np.zeros((N_e,iter+mx))
    err_mic_signals_without_ANC = np.zeros((N_e,iter+mx))
    err_mic_signals_with_manifold_ANC = np.zeros((N_e,iter+mx))

    # sound_field_with_ANC = np.zeros((n_target,iter+mx))
    # sound_field_without_ANC = np.zeros((n_target,iter+mx))

    secondary_source_signal = np.zeros((N_s,iter+mx))
    manifold_secondary_source_signal = np.zeros((N_s,iter+mx))  #comparing purposes
    weiner_R = []
    for i in tqdm(range(iter)): 
        # print(i)
        #simulation for the reference mics
        for mics in range(N_r):
            for srcs in range(N_p):
                impulse_response = nsrc_to_ref_mics[mics]#,srcs]
                impulse_response = impulse_response[~np.isnan(impulse_response)]
                # impulse_response[np.isnan(impulse_response)] = 0
                i_len = len(impulse_response)
                src_signal = primary_src_signal[srcs,i]
                ref_mic_signals[mics,i:i+i_len]= ref_mic_signals[mics,i:i+i_len]+ src_signal*impulse_response#ref = primary sources * impulse + secondary _sources* impulse
        # for mics in range(N_r):
        #     for srcs in range(N_s):
        #         impulse_response = csrc_to_ref_mics[mics,srcs]#,srcs]
        #         impulse_response = impulse_response[~np.isnan(impulse_response)]
        #         i_len = len(impulse_response)
        #         src_signal = secondary_source_signal[srcs,i-1]
        #         ref_mic_signals[mics,i:i+i_len]= ref_mic_signals[mics,i:i+i_len]+ src_signal*impulse_response#ref = primary sources * impulse + secondary _sources* impulse

        #simulation for error mics and R matrix 
        
        if(i<N_t):
            pass
        else:
            R = []
            for mics in range(N_e):
                x_hat = []
                for srcs in range(N_s):
                    impulse_response = csrc_to_eig_mics[mics,srcs]
                    impulse_response = impulse_response[~np.isnan(impulse_response)][:sig_len]
                    # impulse_response[np.isnan(impulse_response)] = 0
                    i_len = len(impulse_response)
                    #-------------Code for R matrix----------------
                    
                    if(i< i_len):
                        pad_len = i_len*10
                        x = np.pad(ref_mic_signals[:,:i], ((0,0),(pad_len, pad_len)), 'constant', constant_values=0)
                        x = np.fft.rfft(x,axis = 1)*np.fft.rfft(impulse_response[np.newaxis,:],n=x.shape[1],axis=1)

                        x_hat_src = np.fft.irfft(x,axis=1)[:,i-N_t+pad_len:i+pad_len]
                    elif(i>=i_len):

                        if(N_t<=i_len):
                            x = np.pad(ref_mic_signals[:,i-i_len:i], ((0,0),(0, i_len)), 'constant', constant_values=0)
                            x = np.fft.rfft(x,axis = 1)*np.fft.rfft(impulse_response[np.newaxis,:],n=x.shape[1],axis=1)

                            x_hat_src = np.fft.irfft(x,axis=1)[:, i_len-N_t: i_len]
                        elif(N_t>i_len):
                            pad_len = N_t*10
                            x = np.pad(ref_mic_signals[:,:i], ((0,0),(pad_len, pad_len)), 'constant', constant_values=0)
                            x = np.fft.rfft(x,axis = 1)*np.fft.rfft(impulse_response[np.newaxis,:],n=x.shape[1],axis=1)

                            x_hat_src = np.fft.irfft(x,axis=1)[:,i-N_t+pad_len:i+pad_len]
                    x_hat.append(x_hat_src) 
                x_hat = np.array(x_hat) 
                    #---------------------------------------------
                #-------------Code related to R matrix----------------
                R.append(x_hat)
            R = np.array(R)
            # weiner_R.append(R)
            # print(R.shape)
            # lr = 1e-3/((N_t+1)*np.mean(np.abs(R)**2)+1e-3)
            # beta = 1e-8/lr
            #make Rx and update w
            e = err_mic_signals[:,i] #np.reshape(err_mic_signals[:,i],(N_e,1))
            W = (1-lr*beta)*W - lr*np.matmul(R.T,e).T
            # manifold_W = (1-lr*beta)*manifold_W - lr*np.matmul(R.T,e).T
            
            for srcs in range(N_s):
                secondary_source_signal[srcs,i] = np.sum(np.multiply(W[srcs],ref_mic_signals[:,i-N_t:i])) 
                # manifold_secondary_source_signal[srcs,i] = np.sum(np.multiply(manifold_W[srcs],ref_mic_signals[:,i-N_t:i])) 
            # # print(i,ref_mic_signals[:,i-N_t:i].flatten())#secondary_source_signal[:,i], np.dot(W_hat[srcs].flatten(),ref_mic_signals[:,i-N_t:i].flatten()))

            #------------------------------------------------------
        for srcs in range(N_s):
            for mics in range(N_e):
                impulse_response = csrc_to_eig_mics[mics,srcs]
                impulse_response = impulse_response[~np.isnan(impulse_response)]
                # impulse_response[np.isnan(impulse_response)] = 0

                i_len = len(impulse_response)
                
                src_signal = secondary_source_signal[srcs,i]
                src_signal_with_manifold_ANC = manifold_secondary_source_signal[srcs,i]
                src_signal_without_ANC = 0 ##for evaluation
                        
                err_mic_signals[mics,i:i+i_len]= err_mic_signals[mics,i:i+i_len]+ src_signal*impulse_response   #err = primary sources * impulse + secondary _sources* impulse
                err_mic_signals_without_ANC[mics,i:i+i_len]= err_mic_signals_without_ANC[mics,i:i+i_len]+ src_signal_without_ANC*impulse_response #for comparing
                err_mic_signals_with_manifold_ANC[mics,i:i+i_len] = err_mic_signals_with_manifold_ANC[mics,i:i+i_len]+ src_signal_with_manifold_ANC* impulse_response
            # for mics in range(n_target):
            #     impulse_response = csrc_to_trgt_mics[mics,srcs]
            #     impulse_response = impulse_response[~np.isnan(impulse_response)]
            #     # impulse_response[np.isnan(impulse_response)] = 0

            #     i_len = len(impulse_response)
                
            #     src_signal = secondary_source_signal[srcs,i]
            #     src_signal_without_ANC = 0 ##for evaluation
                        
            #     sound_field_with_ANC[mics,i:i+i_len]= sound_field_with_ANC[mics,i:i+i_len]+ src_signal*impulse_response   #err = primary sources * impulse + secondary _sources* impulse
            #     sound_field_without_ANC[mics,i:i+i_len]= sound_field_without_ANC[mics,i:i+i_len]+ src_signal_without_ANC*impulse_response #for comparing

            
        for srcs in range(N_p):
            for mics in range(N_e):

                impulse_response = nsrc_to_eig_mics[mics] #if multiplr noise sources,srcs]
                impulse_response = impulse_response[~np.isnan(impulse_response)]
                # impulse_response[np.isnan(impulse_response)] = 0

                i_len = len(impulse_response)
                
                src_signal = primary_src_signal[srcs,i]
                src_signal_without_ANC = src_signal ##for evaluation
                        
                err_mic_signals[mics,i:i+i_len]= err_mic_signals[mics,i:i+i_len]+ src_signal*impulse_response  #err = primary sources * impulse + secondary _sources* impulse
                err_mic_signals_without_ANC[mics,i:i+i_len]= err_mic_signals_without_ANC[mics,i:i+i_len]+ src_signal_without_ANC*impulse_response #for comparing
                err_mic_signals_with_manifold_ANC[mics,i:i+i_len] = err_mic_signals_with_manifold_ANC[mics,i:i+i_len]+ src_signal* impulse_response

            # for mics in range(n_target):
            #     impulse_response = nsrc_to_trgt_mics[mics] #if multiplr noise sources ,srcs]
            #     impulse_response = impulse_response[~np.isnan(impulse_response)]
            #     # impulse_response[np.isnan(impulse_response)] = 0

            #     i_len = len(impulse_response)
            #     src_signal = primary_src_signal[srcs,i]
            #     src_signal_without_ANC = src_signal ##for evaluation
                        
            #     sound_field_with_ANC[mics,i:i+i_len]= sound_field_with_ANC[mics,i:i+i_len]+ src_signal*impulse_response  #err = primary sources * impulse + secondary _sources* impulse
            #     sound_field_without_ANC[mics,i:i+i_len]= sound_field_without_ANC[mics,i:i+i_len]+ src_signal_without_ANC*impulse_response #for comparing
            

def GCC_Phat(n_look_directions,grid_center,n_training_mics,train_mic_loc,rir_at_train,sig_len,mode):

    planewave_candidate_directions, _, theta, phi = fibonacci_sphere_grid(1,n_look_directions,grid_center)
    planewave_candidate_directions_centered = planewave_candidate_directions-grid_center[:,np.newaxis]
    distance_vector_matrix = np.zeros((n_training_mics,n_training_mics,3))
    for i in range(n_training_mics):
        for j in range(n_training_mics):
            distance_vector_matrix[i,j] = train_mic_loc[:,i]-train_mic_loc[:,j]
    distance_matrix = dist(distance_vector_matrix[:,:,0],distance_vector_matrix[:,:,1],distance_vector_matrix[:,:,2])

    look_dir_vs_mic_pair_angle_matrix = np.zeros((n_training_mics,n_training_mics,n_look_directions))
    for i in range(n_look_directions):
        look_dir_vs_mic_pair_angle_matrix[:,:,i] = np.dot(distance_vector_matrix,planewave_candidate_directions_centered[:,i])/(distance_matrix*dist(planewave_candidate_directions_centered[0,i],planewave_candidate_directions_centered[1,i],planewave_candidate_directions_centered[2,i])+1*np.eye(n_training_mics))

    speed_of_sound = 343
    TDOA_matrix = (look_dir_vs_mic_pair_angle_matrix*distance_matrix[:,:,np.newaxis])*room_fs/speed_of_sound


    mode = 'dft'
    if(mode == 'spectrogram'):
        window_size = 64
        hop_size = int(window_size*0.25)
        zero_padding = 0
        analysis_window = 'hann'
        mic_spectrograms = []
        for i in range(n_training_mics):
            spectrogram,time,freq,shift = STFT(rir_at_train[i],window_size,hop_size,zero_padding,analysis_window,room_fs)
            mic_spectrograms.append(spectrogram)   
        mic_spectrograms = np.array(mic_spectrograms)

        STFT_cross_correlation = np.zeros((n_training_mics,n_training_mics,mic_spectrograms.shape[1],mic_spectrograms.shape[2]),dtype=complex)
        for i in range(n_training_mics):
            for j in range(n_training_mics):
                STFT_cross_correlation[i,j] = mic_spectrograms[i,:,:]*np.conjugate(mic_spectrograms[j,:,:])

        look_dirs_matrix = []
        for i in range(mic_spectrograms.shape[2]):
            look_dirs_i = np.zeros((n_look_directions))
            for j in range(n_look_directions):
                y = STFT_cross_correlation[:,:,:,i]*np.exp(1j*np.fft.rfftfreq(window_size)[np.newaxis,np.newaxis,:]*TDOA_matrix[:,:,j][:,:,np.newaxis])
                look_dirs_i[j] = (np.abs(np.sum(np.sum(y,axis=2))))
            look_dirs_matrix.append(look_dirs_i)
        look_dirs_matrix = np.array(look_dirs_matrix)
    elif(mode== 'dft'):
        mic_dft = []
        for i in range(n_training_mics):
            dft = np.fft.rfft(rir_at_train[i])
            mic_dft.append(dft)   
        mic_dft = np.array(mic_dft)

        FFT_cross_correlation = np.zeros((n_training_mics,n_training_mics,mic_dft.shape[1]),dtype=complex)
        for i in range(n_training_mics):
            for j in range(n_training_mics):
                FFT_cross_correlation[i,j,:] = mic_dft[i]*np.conjugate(mic_dft[j])/(np.abs(mic_dft[i])*np.abs(np.conjugate(mic_dft[j])))

        look_dirs = np.zeros((n_look_directions))
        for j in range(n_look_directions):
            y = FFT_cross_correlation*np.exp(1j*np.fft.rfftfreq(sig_len)[np.newaxis,np.newaxis,:]*TDOA_matrix[:,:,j][:,:,np.newaxis])
            look_dirs[j] = (np.abs(np.sum(np.sum(y,axis=2))))

        look_dirs_matrix = look_dirs
    return look_dirs_matrix


def gps_solve(distances_to_station, stations_coordinates):


	def error(x, c, r):
		return sum([(np.linalg.norm(x - c[i]) - r[i]) ** 2 for i in range(len(c))])

	l = len(stations_coordinates)
	S = sum(distances_to_station)
	# compute weight vector for initial guess
	W = [((l - 1) * S) / (S - w) for w in distances_to_station]
	# get initial guess of point location
	x0 = sum([W[i] * stations_coordinates[i] for i in range(l)])
	# optimize distance from signal origin to border of spheres
	return minimize(error, x0, args=(stations_coordinates, distances_to_station), method='Nelder-Mead').x



def LMS(u,d,n_filt_taps,mu):
    #u = input signnal
    #d - desired signal
    sig_len = u.shape[0]
    iter = sig_len
    w = np.zeros(n_filt_taps)
    D_hat = []
    Error = []
    for i in range(iter):
        if(i<n_filt_taps):
            pass
        else:
            u_in = np.flip(u[i-n_filt_taps:i]) #np.flip(u[i-n_filt_taps:i])
            pow = np.dot(u_in.T,u_in)+1e-6
            d_hat = np.matmul(w.T,u_in)
            e = d[i]-d_hat
            w = w + mu*u_in*e/pow 
            D_hat.append(d_hat)
            Error.append(e)
    D_hat = np.array(D_hat)
    Error = np.array(Error)
    return D_hat,Error,w



