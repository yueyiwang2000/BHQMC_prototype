import matplotlib.pyplot as plt
import numpy as np
import ast
import glob
from collections import defaultdict
import scipy.special as sp
from MC_lib_essential import *

def plot_compare(maxorder):
    for order in np.arange(maxorder)+1:
        res_prefix='bold_Example/'
        prefix='logs_20250304_191355/'
        
        taulist2=np.loadtxt('./answer_from_yueyi/'+prefix+'Stval.{}'.format(order),unpack=True)[0]
        Sm_read=np.loadtxt('./answer_from_yueyi/'+prefix+'Stval.{}'.format(order),unpack=True)[1:]
        Ge_read=np.loadtxt('./answer_from_yueyi/'+prefix+'g00.{}'.format(order),unpack=True)[1:]
        if order<=6:
            taulist=np.loadtxt('./{}/dSig.{}.dat'.format(res_prefix,order),unpack=True)[0]
            Sm_ref=np.loadtxt('./{}/dSig.{}.dat'.format(res_prefix,order),unpack=True)[1:]
            Ge_ref=np.loadtxt('./{}/dG00.{}.dat'.format(res_prefix,order),unpack=True)[1:]

            plt.plot(taulist,Sm_ref[0],label='ref empty')
            plt.plot(taulist,Sm_ref[3],label='ref double')
        plt.plot(taulist2,Sm_read[0],label='MC empty')
        plt.plot(taulist2,Sm_read[3],label='MC double')
        plt.title('order {}: Sm for 0 and 2'.format(order))
        plt.legend()
        plt.show()

        plt.plot(taulist2,Sm_read[1],label='MC up')
        plt.plot(taulist2,Sm_read[2],label='MC dn')
        if order<=6:
            plt.plot(taulist,Sm_ref[1],label='ref up')
            plt.plot(taulist,Sm_ref[2],label='ref dn')
        plt.title('order {}: Sm for up and dn'.format(order))
        plt.legend()
        plt.show()

        plt.plot(taulist2,Ge_read[0],label='MC up')
        plt.plot(taulist2,Ge_read[1],label='MC dn')
        if order<=6:
            plt.plot(taulist,Ge_ref[0],label='ref[0]')
            plt.plot(taulist,Ge_ref[1],label='ref[1]')
        plt.title('order {}: Ge for up and dn'.format(order))
        plt.legend()
        plt.show()
    return 0

def plot_compare2(maxorder):
    for order in np.arange(maxorder)+1:
        res_prefix='answer_from_kristjan/'
        # res_prefix='bold_Example/'
        # prefix='4_5M/'
        prefix=''
        taulist2=np.loadtxt('./answer_from_yueyi/'+prefix+'Stval.{}'.format(order),unpack=True)[0]
        Sm_read=np.loadtxt('./answer_from_yueyi/'+prefix+'Stval.{}'.format(order),unpack=True)[1:]
        Ge_read=np.loadtxt('./answer_from_yueyi/'+prefix+'g00.{}'.format(order),unpack=True)[1:]

        taulist=np.loadtxt('./{}/Stval.{}'.format(res_prefix,order),unpack=True)[0]
        Sm_ref=np.loadtxt('./{}/Stval.{}'.format(res_prefix,order),unpack=True)[1:]
        Ge_ref=np.loadtxt('./{}/g00.{}'.format(res_prefix,order),unpack=True)[1:]
        plt.plot(taulist2,Sm_read[0],label='MC empty')
        plt.plot(taulist2,Sm_read[3],label='MC double')
        plt.plot(taulist,Sm_ref[0],label='ref empty')
        plt.plot(taulist,Sm_ref[2],label='ref double')
        plt.title('order {}: Sm for 0 and 2'.format(order))
        plt.legend()
        plt.show()

        plt.plot(taulist2,Sm_read[1],label='MC up')
        plt.plot(taulist2,Sm_read[2],label='MC dn')
        plt.plot(taulist,Sm_ref[1],label='ref')
        plt.title('order {}: Sm for up and dn'.format(order))
        plt.legend()
        plt.show()

        plt.plot(taulist2,Ge_read[0],label='MC up')
        plt.plot(taulist2,Ge_read[1],label='MC dn')
        plt.plot(taulist,Ge_ref[0],label='ref')
        plt.title('order {}: Ge for up and dn'.format(order))
        plt.legend()
        plt.show()
    return 0

def plot_histogram():
    nprocs=8
    for order in np.arange(nprocs)+1:
        with open('./histogram/hist_{}.txt'.format(order), 'r') as f:
            lines = f.readlines()
            x = [int(line.split(':')[0]) for line in lines]
            y = [int(line.split(':')[1]) for line in lines]
            plt.plot(x, y, label='order {}'.format(order))
    plt.legend()
    plt.show()
    return 0

def read_histogram(filename):
    """
    读取文件，每一行的格式为 "tuple: number"，
    将其解析为字典，键是 tuple，值是 float 数字。
    """
    hist={}
    data = {}
    with open(filename, 'r') as f:
        for line in f:
            line = line.strip()
            if not line:  # 忽略空行
                continue
            try:
                # 按第一个冒号分割成两部分
                key_str, hist_str,value_str = line.split(':', 2)
                # 使用 literal_eval 安全解析 tuple 字符串
                key = ast.literal_eval(key_str.strip())
                # 将数值部分转换为 float
                hist[key] = float(hist_str.strip())
                data[key] = float(value_str.strip())
            except Exception as e:
                print(f"Error processing line: {line}\nError: {e}")
    return hist,data

def all_histogram():
    nprocs=8
    aggregated = defaultdict(float)
    aggregated_data = defaultdict(float)
    for order in np.arange(nprocs):
        filename = './answer_from_yueyi/histogram/hist_{}.txt'.format(order)  # 根据需要修改文件路径
        hist,data = read_histogram(filename)
        for key, value in hist.items():
            aggregated[key] += value
        for key, value in data.items():
            aggregated_data[key] += value
    # save the aggregated histogram to a file
    sfclist=[]
    signlist=[]
    with open('./answer_from_yueyi/histogram/hist_all.txt', 'w') as f:
        for key, value in aggregated.items():
            f.write(f'{key}: {value}\n')
            #unpack the tuple
            diag=np.array(key[0])
            dirspin=np.array(key[1])
            sfclist.append(best_rotation_config( diag, dirspin)[2])
            signlist.append(np.sign(np.sum(dirspin)))
    x_indices = np.arange(len(aggregated))
    keys=sfclist
    values = list(aggregated.values())
    # plt.bar(x_indices, values)
    # plt.xticks(x_indices, keys)#, rotation=90   this is symmetry factor
    # plt.show()
    return aggregated,aggregated_data

def read_alldiagrams():
    filename = './answer_from_yueyi/histogram/alldiagrams.txt' 
    # filename = './answer_from_yueyi/4_30M/hist_all.txt' 
    alldiagrams,data = read_histogram(filename)
    diagrams=[]
    sfclist=[]
    signlist=[]
    allvolumns=np.array([2,2,14/3,35])
    # print(alldiagrams)
    for key,value in alldiagrams.items():
        value=1/best_rotation_config(np.array(key[0]),np.array(key[1]))[2]
        # print(key,value)
        order=len(np.array(key[1]))
        diagrams.append((np.array(key[0]),np.array(key[1]),value/allvolumns[order-1]))
        sfclist.append(best_rotation_config( np.array(key[0]), np.array(key[1]))[2])
        signlist.append(np.sign(np.sum(np.array(key[1]))))
    x_indices = np.arange(len(sfclist))
    keys=sfclist
    values = list(alldiagrams.values())
    # plt.bar(x_indices, values)
    # plt.xticks(x_indices, keys)#, rotation=90   this is symmetry factor
    # plt.show()
    
    return diagrams

def Phi_from_histogram(maxorder):
    '''
    from the collected histogram try to do normalization and get the Phi
    '''
    Phi=np.zeros(maxorder)
    aggregated,aggregated_data = all_histogram()
    beta=25
    for item,value in aggregated.items():
        diag=np.array(item[0])
        dirspin=np.array(item[1])
        order=len(dirspin)
        sfc=best_rotation_config(diag,dirspin)[2]
        dphi=aggregated_data[item]/value*   beta**(2*order-1)/sp.factorial(order*2-1)/sfc# normfactor=volumn/sfc*1/N
        # print(item,dphi)
        Phi[order-1]+=dphi
        # print(item,value)
    print(Phi)
    return 0

def sign_from_histogram(given_order):
    maxorder=6
    aggregated,aggregated_data = all_histogram()
    ordercount=np.zeros(maxorder)
    pp_abs=Counter()# a counter for all the PP states
    pp_sign=Counter()
    sign_order=np.zeros(maxorder)
    abs_order=np.zeros(maxorder)
    sign_reduced=np.zeros(maxorder)
    for item,value in aggregated.items():
        diag=np.array(item[0])
        dirspin=np.array(item[1])
        order=len(dirspin)
        sign=sign_anticommutator(diag,dirspin)*perm_evenodd(diag)
        ordercount[order-1]+=1
        PPs,allstates=PPstates(diag,dirspin)
        # if order==given_order:  
        for ipp in np.arange(PPs,dtype=int):
            pp_abs[tuple(smallest_state(allstates[ipp]))]+=1
            pp_sign[tuple(smallest_state(allstates[ipp]))]+=sign
            sign_order[order-1]+=sign
            abs_order[order-1]+=1
    for key,value in pp_abs.items():
        if value>1:
            order=len(key)//2
            if np.abs(pp_sign[key])<value:
                sign_reduced[order-1]+=value
            print('STATE:{}, AVGSIGN:{}/{}'.format(key,pp_sign[key],value))
        
    np.set_printoptions(suppress=True)
    # print('ordercount:',ordercount)
    print('brute force:')
    print('sign_order:',sign_order)
    print('abs_order:',abs_order)
    print('determinant MC')
    print('sign_reduced:',sign_reduced)



    return 0

if __name__ == '__main__':
    # print(read_alldiagrams())
    # read_alldiagrams()
    # aggregated = all_histogram()
    # Phi_from_histogram(5)
    # print(aggregated)
    # plot_compare('bold_Example/',4)
    # sign_from_histogram(4)
    plot_compare(8)