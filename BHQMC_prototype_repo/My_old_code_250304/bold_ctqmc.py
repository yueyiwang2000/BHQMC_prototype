from MC_lib_essential import *
import NCAOCA
import svd_lib as svd
from Markov_Chains import *
import scipy.special as sp
from scipy.interpolate import make_interp_spline
from scipy.integrate import quad,simps
from mpi4py import MPI
from collections import Counter
import sys,logging,os,json
from datetime import datetime
import cProfile, pstats

'''

'''

comm = MPI.COMM_WORLD
rank = comm.Get_rank()
size = comm.Get_size()


def Next_valid_config_bold(maxorder, minorder,beta,diag,dirspin,tauarray):
    '''
    propose a new valid config. only use 3 types of updates described above. If meet a invalid state, go back to the previous valid state and re-propose.
    Conceptually this entire function should be understood as the proposing part. i.e. magically we always propose valid states through this function.
    '''
    ifvalid=0
    # if we propose a state which is prohiited by pauli principle, we go back to the previous valid state and re-propose.
    # Next step plan:
    # if we propose a state which has too high order, we keep generating new states based on this state but not go back to the previous valid state.
    
    newdiag=diag.copy()
    newdirspin=dirspin.copy()
    newtauarray=tauarray.copy()
    while not ifvalid:
        newdiag,newdirspin,newtauarray=propose_new_config(maxorder,minorder, newdiag,newdirspin,newtauarray,beta)# here we could re-propose a new state from diag and dirspin, or from newdiag and newdirspin. But the latter improves the ergodicity.
        # newdiag,newdirspin,newtauarray=propose_new_config_plain(maxorder,minorder,newdiag,newdirspin,newtauarray,beta)
        

        if PPconfigs(newdiag,newdirspin)>0 and (np.shape(newdiag)[0]//2==1 or check_skeleton_final(newdiag)):#allow order 1 to be valid.
            ifvalid=1
            # After proposing a new state usually we want to rotate it. But the rotation of time points can be ambiguous. 
            # Here I am trying to only use rotated diag and dirspin for histogram counting? Not sure if this is correct.
            
    return newdiag,newdirspin,newtauarray

def Next_tarray(tarray,beta):
    '''
    Here i would like to set my tarrat to be (0,t1,t2,..,t_(2n-1))
    if we update the time 0, we shift all other time points by the same amount.
    '''
    newtarray=tarray.copy()
    ind=np.random.randint(np.shape(tarray)[0]-1)# tauarray has the size of 2n+1.
    if ind>0:
        newtarray[ind]=np.random.rand()*(tarray[ind+1]-tarray[ind-1])+tarray[ind-1]
    elif ind==0:
        rand_amount=np.random.rand()*(tarray[1]+beta-tarray[-2])-(beta-tarray[-2])
        # print(rand_amount,tarray[1]+beta-tarray[-2])
        newtarray[1:-1]-=(rand_amount)# the last time point is fixed to be beta. the first time point is fixed to be 0. change others.
    # newtarray=np.sort(newtarray)
    # print(newtarray,ind)
    return newtarray,ind

def dPhi(diag,dirspin,tauarray,states,delta,Gm,beta,ifsign=0):
    '''
    Here we calculate the dPhi for each state. basically dPhi is the product of hybs and Gms.
    Here Gm and deltas are considered as splines.
    states: pseudo particle states for each Gm.
    For performance it is better to calculate dPhi without the sign. Now the output will be always positive?
    '''
    # return 1# only used for testing.
    dPhi=1
    n=np.shape(diag)[0]//2
    for i in np.arange(2*n):
        dPhi*=Gm[states[i]](tauarray[i+1]-tauarray[i])
    for i in np.arange(n):
        dir=dirspin[i]%2
        del_t=((tauarray[diag[2*i+1]]-tauarray[diag[2*i]])*(1-dir*2)+beta*dir)#if dir=0,del_t=t2-t1;if dir=1,del_t=t1+beta-t2
        spin=dirspin[i]//2
        dPhi*=delta[spin](del_t)
    if ifsign:
        sign=sign_anticommutator(diag,dirspin)*perm_evenodd(diag)
        dPhi*=sign
    return dPhi

def Gm_Delta_array(diag,dirspin,tauarray,states,delta,Gm,beta):
    '''
    Here we calculate the dPhi for each state. basically dPhi is the product of hybs and Gms.
    Here Gm and deltas are considered as splines.
    states: pseudo particle states for each Gm.
    For performance it is better to calculate dPhi without the sign. Now the output will be always positive?
    '''
    n=np.shape(diag)[0]//2
    Gm_array=np.zeros(2*n)
    delta_array=np.zeros(n)
    
    for i in np.arange(2*n):
        Gm_array[i]=Gm[states[i]](tauarray[i+1]-tauarray[i])
    for i in np.arange(n):
        dir=dirspin[i]%2
        del_t=((tauarray[diag[2*i+1]]-tauarray[diag[2*i]])*(1-dir*2)+beta*dir)#if dir=0,del_t=t2-t1;if dir=1,del_t=t1+beta-t2
        spin=dirspin[i]//2
        delta_array[i]=delta[spin](del_t)
    return Gm_array,delta_array

def Gm_Delta_array_update_t(diag,dirspin,Gm_arr_old,Delta_arr_old,tauarray_new,tind,states,delta,Gm,beta):
    '''
    update the Gm and Delta array when we update the time points. a lazy version.
    '''
    n=np.shape(diag)[0]//2
    Gm_arr=Gm_arr_old.copy()
    Delta_arr=Delta_arr_old.copy()
    Gm_arr[tind]=Gm[states[tind]](tauarray_new[tind+1]-tauarray_new[tind])
    if tind>0:
        Gm_arr[tind-1]=Gm[states[tind-1]](tauarray_new[tind]-tauarray_new[tind-1])
    else:
        Gm_arr[2*n-1]=Gm[states[2*n-1]](tauarray_new[2*n]-tauarray_new[2*n-1])

    hybind=np.where(diag==tind)[0][0]//2
    dir=dirspin[hybind]%2
    del_t=((tauarray_new[diag[2*hybind+1]]-tauarray_new[diag[2*hybind]])*(1-dir*2)+beta*dir)#if dir=0,del_t=t2-t1;if dir=1,del_t=t1+beta-t2
    Delta_arr[hybind]=delta[dirspin[hybind]//2](del_t)

    return Gm_arr,Delta_arr

def Sample_bold(params,splined_Gm,splined_delta,ut,PhiNCA,PhiOCA,logger,log_dir):#
    '''
    the main function for sampling.
    '''
    maxorder=params['Norder']
    beta=params['beta']
    t_measure=params['t_measure']
    maxit=params['Maxit']
    log_print=params['log_print']
    prob_topo=params['prob_topo']
    prob_globalt=params['prob_tg']
    lmax=params['svd_lmax']
    prefix_out=params['prefixout']



#----------initialization ---------
    diag=np.array([0,1])# 
    dirspin=np.array([0])
    tauarray=np.random.rand(np.shape(diag)[0]+1)*beta
    tauarray[0]=0
    tauarray[-1]=beta# we fix the first and last time points to be 0 and beta.
    tauarray=np.sort(tauarray)# SORT IT.
    newdiag=diag.copy()
    newdirspin=dirspin.copy()
    
    # initialization of the first state
    order=np.shape(dirspin)[0]
    dPhi_old=np.array([0,0],dtype=float)# sometimes we need 2 pp states for a single configuration. but sometimes we just have one.
    dPhi_new=np.array([0,0],dtype=float)
    Gm_array_old=np.zeros((2,2*maxorder))# always reserve the space for the maximum order.
    Delta_array_old=np.zeros((2,maxorder))
    Gm_array_new=np.zeros((2,2*maxorder))
    Delta_array_new=np.zeros((2,maxorder))
    PPs,allstates=PPstates(diag,dirspin)
    for i in np.arange(PPs,dtype=int):
        Gm_array_old[i,:order*2],Delta_array_old[i,:order]=Gm_Delta_array(diag,dirspin,tauarray,allstates[i],splined_delta,splined_Gm,beta)
        dPhi_old[i]=np.prod(Gm_array_old[i,:order*2])*np.prod(Delta_array_old[i,:order])
        # dPhi_old[i]=dPhi(diag,dirspin,tauarray,allstates[i],splined_delta,splined_Gm,beta)# sometimes we have 2 PP states but most times we have 1. if we have only 1 the second phi is 0.
    sign=sign_anticommutator(diag,dirspin)*perm_evenodd(diag)
    


    # randomize the random seed
    np.random.seed(np.random.randint(1000000) + rank*1000)
    minorder=1
    states_visited=Counter()# for normalization
    states_values=Counter()# for sampling
    Vphys=np.zeros(maxorder-minorder+1)

    physical_visits=np.zeros(maxorder-minorder+1)
    c_Sm=np.zeros((maxorder-minorder+1,4,np.shape(ut)[0]))# svd coefficients for Pseudoparticle self energy  index:(m,lmax)
    c_Ge=np.zeros((maxorder-minorder+1,2,np.shape(ut)[0]))# svd coefficients for electron Green's function   index:(spin,lmax)
    order_list=np.arange(maxorder-minorder+1)+minorder

    # for test without SVD. not used.
    # taunum=50# if there is no SVD, we need to define the number of time points.
    # Sm_woSVD=np.zeros((maxorder-minorder+1,4,taunum))# a test: calculate Sm without SVD
    # Ge_woSVD=np.zeros((maxorder-minorder+1,2,taunum))
    # validsteps=np.zeros(maxorder-minorder+1)


    # some parameters for normalization
    est_res=np.array([PhiNCA,PhiOCA])# analytical Phi for first 2 orders. for normalization.

    # some statistics
    Nacc=0# number of accepted steps
    Nacc_topo=0# number of accepted topological updates
    Nacc_topo_valid=0# number of accepted topological updates,which is not the same as the previous one.
    Nacc_topo_total=0# number of accepted topological updates
    Nacc_topo_order=np.zeros(3)# order up, order keep, order dn.
    Nrej_topo_order=np.zeros(3)
    identical_proposed=0

    # some constants
    sqrtbeta=beta**0.5
    beta3half=beta**1.5
    sqrtbetalist=sqrtbeta**np.arange(maxorder-minorder+1)
    betalist=beta**np.arange(maxorder-minorder+1)



    # reweighting
    # basic idea is, the higher order is visited more times, but just scales like power law but not exponentially more.  
    desired_hist=(np.arange(maxorder)+1)**2# relative distribution of visiting at each order we want. could be tuned.
    desired_hist[0]=4
    desired_distribution=desired_hist[:maxorder-minorder+1]/np.sum(desired_hist[:maxorder-minorder+1])
    weight=np.ones(maxorder-minorder+1)/(maxorder-minorder+1)
    recalc_weight_t=np.array([0.1,0.2,0.3])*maxit
    recalc_weight_t=np.array(recalc_weight_t,dtype=int)

    # for i in tqdm(np.arange(maxit,dtype=int)) :
    for i in np.arange(maxit,dtype=int) :    
#----------PROPOSE A NEW STATE  ---------
        dPhi_new=np.zeros(2)
        # Gm_array_new=np.zeros((2,2*maxorder))
        # Delta_array_new=np.zeros((2,maxorder))
        if np.random.rand()<prob_topo:
            topo_update=1
            if_identical=0# it is always possible to propose an identical state. in this case we don't need to update the PP states.
            newdiag,newdirspin,newtauarray=Next_valid_config_bold(maxorder,minorder,beta,diag,dirspin,tauarray)# THIS IS THE PROPOSING PART.
            if np.array_equal(newdiag,diag)==1 and np.array_equal(newdirspin,dirspin)==1:
                identical_proposed+=1
                if_identical=1
            if if_identical:
                Gm_array_new=Gm_array_old.copy()
                Delta_array_new=Delta_array_old.copy()
                dPhi_new=dPhi_old.copy()
                neworder=order
                newPPs=PPs
                newallstates=allstates.copy()
                newsign=sign
            else:
                newPPs,newallstates=PPstates(newdiag,newdirspin)# we only update the PP states when we update the topology.
                neworder=np.shape(newdirspin)[0]
                for ipp in np.arange(newPPs,dtype=int):# here we use all new things to update the dPhi
                    Gm_array_new[ipp,:neworder*2],Delta_array_new[ipp,:neworder]=Gm_Delta_array(newdiag,newdirspin,newtauarray,newallstates[ipp],splined_delta,splined_Gm,beta)
                    dPhi_new[ipp]=np.prod(Gm_array_new[ipp,:neworder*2])*np.prod(Delta_array_new[ipp,:neworder])
                # dPhi_new[ipp]=dPhi(newdiag,newdirspin,newtauarray,newallstates[ipp],splined_delta,splined_Gm,beta)# sometimes we have 2 PP states but most times we have 1. if we have only 1 the second phi is 0.
                newsign=sign_anticommutator(newdiag,newdirspin)*perm_evenodd(newdiag)

            
        else:
            topo_update=0
            if np.random.rand()<prob_globalt:# update all t points instead of only one.
                newtauarray=np.random.rand(np.shape(diag)[0]+1)*beta
                newtauarray[0]=0
                newtauarray[-1]=beta# we fix the first and last time points to be 0 and beta.
                newtauarray=np.sort(newtauarray)# SORT IT.
                for ipp in np.arange(PPs,dtype=int):
                    Gm_array_new[ipp,:order*2],Delta_array_new[ipp,:order]=Gm_Delta_array(diag,dirspin,newtauarray,allstates[ipp],splined_delta,splined_Gm,beta)
                    dPhi_new[ipp]=np.prod(Gm_array_new[ipp,:order*2])*np.prod(Delta_array_new[ipp,:order])
            else:# just update one time point. This is lazy but the time configuration may get stucked.
                newtauarray,tchange_ind=Next_tarray(tauarray,beta)
                for ipp in np.arange(PPs,dtype=int):# only use newtauarray.
                    # Gm_array_new[ipp,:order*2],Delta_array_new[ipp,:order]=Gm_Delta_array(diag,dirspin,newtauarray,allstates[ipp],splined_delta,splined_Gm,beta)
                    Gm_array_new[ipp],Delta_array_new[ipp]=Gm_Delta_array_update_t(diag,dirspin,Gm_array_old[ipp],Delta_array_old[ipp],newtauarray,tchange_ind,allstates[ipp],splined_delta,splined_Gm,beta)
                    dPhi_new[ipp]=np.prod(Gm_array_new[ipp,:order*2])*np.prod(Delta_array_new[ipp,:order])
                    # dPhi_new[ipp]=dPhi_update_t(dPhi_old[ipp],diag,dirspin,allstates[ipp],tauarray,newtauarray,tchange_ind,splined_delta,splined_Gm,order*2,beta)# sometimes we have 2 PP states but most times we have 1. if we have only 1 the second phi is 0.
                    # dPhi_new[ipp]=dPhi(diag,dirspin,newtauarray,allstates[ipp],splined_delta,splined_Gm,beta)# sometimes we have 2 PP states but most times we have 1. if we have only 1 the second phi is 0.

        
#---------ACCEPT/REJECT-------
        ratio=np.abs(np.sum(dPhi_new)/np.sum(dPhi_old))
        if topo_update:
            # Remember we took a factor away in the Markov chain. Here we return a beta**(3/2) factor, and another beta**(1/2) factor in the weight.
            # also see Markov_chain.py
            ratio*=beta3half**((neworder-order))#
            ratio*=weight[order-minorder]/weight[neworder-minorder]# here is old/new. if one of the orders is sampled too much, we can tune this ratio to make sure it is sampled evenly.
            # In the proposing/ accepting/ accumulating parts we have this freedom to tune the rates to make sure orders are sampled evenly.
        if np.random.rand()<ratio:#accept
            Nacc+=1
            tauarray=newtauarray.copy()
            Gm_array_old=Gm_array_new.copy()
            Delta_array_old=Delta_array_new.copy()
            dPhi_old=dPhi_new.copy()
            if topo_update==1:# only update these things when there is a topological update.
                if not (np.array_equal(newdiag,diag)==1 and np.array_equal(newdirspin,dirspin)==1):# not identical as before
                    Nacc_topo_valid+=1
                    if neworder>order:
                        Nacc_topo_order[0]+=1
                    elif neworder==order:
                        Nacc_topo_order[1]+=1
                    else:
                        Nacc_topo_order[2]+=1
                Nacc_topo+=1
                diag=newdiag.copy()
                dirspin=newdirspin.copy()
                PPs=newPPs
                allstates=newallstates
                sign=newsign
                order=neworder
        else:
            if topo_update==1:
                if neworder>order:
                    Nrej_topo_order[0]+=1
                elif neworder==order:
                    Nrej_topo_order[1]+=1
                else:
                    Nrej_topo_order[2]+=1

#---------measurement----------
        if i%t_measure==0:# don't measure every step to reduce self-correlation.
            sumPhi=np.sum(dPhi_old)
            order_minorder=order-minorder
            Vphys[order_minorder]+=sign *weight[order_minorder]/sqrtbetalist[order_minorder]   
            for ipp in np.arange(PPs,dtype=int):
                # typically ut has the shape (lmax,taunum)
                for ist,state in enumerate(allstates[ipp,:order*2]):# cutting ith propagator
                    cutG=Gm_array_old[ipp,ist]
                    for l in np.arange(lmax,dtype=int):
                        c_Sm[order_minorder,state,l]+=sign*dPhi_old[ipp]/sumPhi *ut[l](beta-tauarray[ist+1]+tauarray[ist])/cutG       *weight[order_minorder]/sqrtbetalist[order_minorder]# beta**(1/2) factor returned here.
                    # 2 lines below are for testing without SVD.#
                    # bin_ind=int((beta-tauarray[ist+1]+tauarray[ist])/beta*taunum)
                    # Sm_woSVD[order-minorder,state,bin_ind]+=sign*dPhi_old[ipp]/sumPhi/cutG  *weight[order-minorder]/sqrtbetalist[order-minorder]
                if params['cmpPhysG']:
                    for ihyb,dirandspin in enumerate(dirspin):
                        cut_delta=Delta_array_old[ipp,ihyb] 
                        dir=dirandspin%2
                        spin=dirandspin//2
                        for l in np.arange(lmax,dtype=int):
                            del_t=((tauarray[diag[2*ihyb+1]]-tauarray[diag[2*ihyb]])*(1-dir*2)+beta*dir)#if dir=0,del_t=t2-t1;if dir=1,del_t=t1+beta-t2
                            c_Ge[order_minorder,spin,l]+=sign*dPhi_old[ipp] *ut[l](beta-del_t)/sumPhi/cut_delta                     *weight[order_minorder]/sqrtbetalist[order_minorder]
                        # bin_ind=int((beta-del_t)/beta*taunum)
                        # Ge_woSVD[order-minorder,spin,bin_ind]+=sign*dPhi_old[ipp]/sumPhi/cut_delta          *weight[order-minorder]/sqrtbetalist[order-minorder]                    

            physical_visits[order_minorder]+=1#this is the 'physical' visited steps.
            if params['cmp_hist']:
                rotdiag1,rotdirspin1,sfc1=best_rotation_config(diag,dirspin)
                states_visited[(tuple(rotdiag1),tuple(rotdirspin1))]+= 1/sumPhi *weight[order_minorder]/sqrtbetalist[order_minorder]
                states_values[(tuple(rotdiag1),tuple(rotdirspin1))]+=sign *weight[order_minorder]/sqrtbetalist[order_minorder]


#--------reweight different orders----------
        if i in recalc_weight_t:# we'd better collect the data from all ranks and reweight together.
            physical_visits_all = comm.reduce(physical_visits, op=MPI.SUM, root=0)
            if rank==0:
                for iorder in np.arange(maxorder-minorder+1,dtype=int):
                    #Note: sometimes if the punishment of high order is very bad it is possible that the Markov chain never visits some of the orders, and the reweighting will be screwed.
                    # so we add a safety check here. if the order is never visited, we add a very small value.
                    if physical_visits_all[iorder-minorder]<=(0.01*maxit/t_measure/10):
                        physical_visits_all[iorder-minorder]=(0.01*maxit/t_measure/10)
                weight=(physical_visits_all/desired_distribution*weight)/np.sum(physical_visits_all/desired_distribution*weight)
                logger.info('i={}\nphysical_visits={}\nweight:{}'.format(i,physical_visits_all,weight))
                # print('i={}\nphysical_visits={}\nweight:{}'.format(i,physical_visits_all,weight))
            # broadcast the weight to all ranks
            weight = comm.bcast(weight, root=0)
            # after this reweighting, we have 2 choices:
            #1. discard previous measurements and re-accumulate.
            physical_visits=np.zeros_like(physical_visits)
            Vphys=np.zeros_like(Vphys)
            c_Sm=np.zeros_like(c_Sm)
            c_Ge=np.zeros_like(c_Ge)
            #2. keep the previous measurements and adjust previous measurements. Not implemented yet.


#---------print log file----------
        if i%log_print==0:
            logger.info(f"Process {rank}: i={i}")
            # feel free to add anything you want to look at here.
            pass


#-------OUTPUT--------

    # collecting data
    Vphys_all = comm.reduce(Vphys, op=MPI.SUM, root=0)
    c_Sm_all = comm.reduce(c_Sm, op=MPI.SUM, root=0)
    c_Ge_all = comm.reduce(c_Ge, op=MPI.SUM, root=0)
    physical_visits_all = comm.reduce(physical_visits, op=MPI.SUM, root=0)
    Nacc_total = comm.reduce(Nacc, op=MPI.SUM, root=0)
    Nacc_topo_total = comm.reduce(Nacc_topo, op=MPI.SUM, root=0)
    Nacc_topo_valid_total = comm.reduce(Nacc_topo_valid, op=MPI.SUM, root=0)
    identical_proposed_total=comm.reduce(identical_proposed, op=MPI.SUM, root=0)
    Nrej_topo_order_total=comm.reduce(Nrej_topo_order, op=MPI.SUM, root=0)
    Nacc_topo_order_total=comm.reduce(Nacc_topo_order, op=MPI.SUM, root=0)

    # saving the histogram
    sorted_configs = sorted(states_visited.items(), key=custom_sort_key_2) # sort by length, then by diag, then by dirspin. then low orders always come first.
    sorted_visited_configs = {key: value for key, value in sorted_configs}  
    if params['cmp_hist']:
        #print sorted keys and values to a file
        with open(f'{log_dir}/hist_{rank}.txt', 'w') as f:
            for key, value in sorted_visited_configs.items():
                f.write(f'{key}: {value}: {states_values[key]}\n')



    if rank==0:

        Vphys_ave = Vphys_all / size  
        c_Sm_ave = c_Sm_all / size
        c_Ge_ave = c_Ge_all / size
        # validsteps_ave = validsteps_all/size
        physical_visits_ave = physical_visits_all/size
        Nacc_ave = Nacc_total / size
        Nacc_topo_ave = Nacc_topo_total / size
        Nacc_topo_valid_ave=Nacc_topo_valid_total/size
        identical_proposed_ave=identical_proposed_total/size
        Nacc_topo_total_ave=Nacc_topo_order_total/size
        Nrej_topo_order_ave=Nrej_topo_order_total/size
        norm_factor=est_res[0]/Vphys_ave[0]# normalization from NCA
        # norm_factor=np.sum(est_res)/np.sum(Vphys[:2]) # noralization from both NCA and OCA
        # norm_factor=volumn[order_list-minorder]/validsteps_ave[order_list-minorder]
        # print('norm_factor_NCA={} norm_factor={}'.format(norm_factor_NCA,norm_factor))
        Phi=Vphys_ave*norm_factor
        c_Sm_ave*=(norm_factor)
        c_Ge_ave*=(norm_factor)
        # Sm_woSVD_ave*=(norm_factor*taunum/beta)
        # Ge_woSVD_ave*=(norm_factor*taunum/beta)

        print('Physical visited steps(%) \t',physical_visits_ave/np.sum(physical_visits_ave)*100)
        print('analytical result         \t',est_res)
        print('Phi normalized from NCA   \t',Phi)
        print('Nacc={}/{} Nacc_topo={} Nacc_topo_valid={} id_proposed={} alltoposteps={}'.format(Nacc_ave,maxit,Nacc_topo_ave,Nacc_topo_valid_ave,identical_proposed_ave,maxit*prob_topo))
        print('Nacc_topo_total={} Nrej_topo_order={}'.format(Nacc_topo_total_ave,Nrej_topo_order_ave))
        return Phi,c_Sm_ave,c_Ge_ave#,Sm_woSVD_ave,Ge_woSVD_ave
    else:
        return 0,0,0#,0,0



def launch_bold_ctqmc(params):
    beta=params['beta']
    maxorder=params['Norder']
    lmax=params['svd_lmax']
    prefix_out=params['prefixout']
#-------initialize log file----------
    if rank == 0:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        log_dir = f"{prefix_out}/logs_{timestamp}"
        os.makedirs(log_dir, exist_ok=True)
        with open(f'{log_dir}/params.json', 'w') as f:
            json.dump(params, f, indent=4)
    else:
        log_dir = None
    log_dir = comm.bcast(log_dir, root=0)
    logger = logging.getLogger(f"bold_ctqmc.log.{rank}")
    logger.setLevel(logging.DEBUG)
    log_file = os.path.join(log_dir, f'bold_ctqmc.log.{rank}')
    file_handler = logging.FileHandler(log_file, mode='w')
    file_handler.setLevel(logging.DEBUG)
    formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    logger.info(f"Process {rank} started.")





    taunum_U=10000# a lazy approach to use a dense grid for SVD.
    taunum_GD=512
    taulist_GD=np.linspace(0,beta,taunum_GD)#
    taulist_U=(np.arange(taunum_U-1)+0.5)/(taunum_U-1)*beta#
    taulist_woSVD=(np.arange(50)+0.5)/(50)*beta# for woSVD
    Gm_read=np.loadtxt(params['g00'],unpack=True)[1:]
    delta_read=np.loadtxt(params['Delta'],unpack=True)[1:]

    # currently these data read from give files are defined at t=np.linspace(0,beta,taunum) this is not good. to make svd works easily we need to make them defined at taulist2=(np.arange(taunum-1)+0.5)/(taunum-1)*beta
    Gm=np.zeros((4,taunum_GD))#0,up,dn,2
    delta=np.zeros((2,taunum_GD))#up,dn
    Gm[0,:]=Gm_read[0]#0
    Gm[1,:]=Gm_read[1]#up
    Gm[2,:]=Gm_read[1]#dn, input date is spinless. up=dn
    Gm[3,:]=Gm_read[3]#double
    delta[0,:]=delta_read[0]#up
    delta[1,:]=delta_read[1]#dn
    Q=np.sum(Gm[:,-1])# normalization factor for electron Green's function.
    Nds=np.array([[0,1,0,1],[0,0,1,1]])
    #prepare NCA,OCA
    PhiNCA=NCAOCA.NCA(Gm,delta,beta,ifplot=False)[2]
    PhiOCA=NCAOCA.P_OCAP(taulist_GD,Gm,delta,Nds)[0]

    # prepare the splines
    splined_Gm = [make_interp_spline(taulist_GD, Gm[i, :]) for i in range(Gm.shape[0])]#,k=1
    splined_delta = [make_interp_spline(taulist_GD, delta[i, :]) for i in range(delta.shape[0])]#,k=1

    #prepare svd. 
    # Note1: this svd_prep uses svds function from scipy, which is not deterministic! So we have to generate and then broadcast.
    # Note2: We need a denser tau grid near 0 and beta. This could be done by a double exp mesh which is defined in svd_lib.py.
    # Note3: But now I am lazy. I just use a brute-force dense grid, which is not significantly slower. and the result looks okay...
    if rank == 0:
        ut = svd.svd_prep(taunum_U-1,beta,lmax)*((taunum_U-1)/beta)**0.5
        # ut,taulist_U=svd.svd_prep2(taunum_U,beta,lmax)
        # for l in range(lmax):
        #     plt.plot(taulist_U,ut[l,:],'o-', label='l={}'.format(l))
        #     plt.legend()
        #     plt.show()
    else:
        ut = np.zeros((lmax,taunum_U-1))
    ut = comm.bcast(ut, root=0)
    # taulist_U = comm.bcast(taulist_U, root=0)# use this when we use svd_prep2.


    splined_ut = [make_interp_spline(taulist_U, ut[i, :]) for i in range(ut.shape[0])]#,k=1
    integral_ut=np.zeros(lmax)
    for i in range(lmax):
        f_squared = lambda x: splined_ut[i](x)**2
        integral=quad(f_squared,0,beta)[0]
        integral_ut[i]=integral
        ut[i,:]=ut[i,:]/np.sqrt(integral)
    splined_ut = [make_interp_spline(taulist_U, ut[i, :]) for i in range(ut.shape[0])]
    # if rank==0:
    #     for i in range(lmax):
    #         f_squared = lambda x: splined_ut[i](x)**2
    #         integral=quad(f_squared,0,beta)[0]
    #         integral_ut[i]=integral
    #         plt.plot(taudense,splined_ut[i](taudense),label='l={} int={}'.format(i,integral))
    #         plt.legend()
    #         plt.show()


    #,Sm_woSVD,Ge_woSVD
    Phi,c_Sm,c_Ge=Sample_bold(params,splined_Gm,splined_delta,splined_ut,PhiNCA,PhiOCA,logger,log_dir)
    c_Ge/=Q# physical Green's function is normalized by Q.

    # read the Sm for reference
    if rank==0:
        for order in np.arange(maxorder)+1:
            Sm_restored=np.dot(c_Sm[order-1],ut)
            Sm_data=np.zeros((taunum_U-1,5))
            Sm_data[:,0]=taulist_U
            Sm_data[:,1]=Sm_restored[0]
            Sm_data[:,2]=Sm_restored[1]
            Sm_data[:,3]=Sm_restored[2]
            Sm_data[:,4]=Sm_restored[3]
            np.savetxt('{}/Stval.{}'.format(log_dir,order),Sm_data)
            if params['cmpPhysG']:
                Ge_restored=np.dot(c_Ge[order-1],ut)
                Ge_data=np.zeros((taunum_U-1,3))
                Ge_data[:,0]=taulist_U
                Ge_data[:,1]=Ge_restored[0]
                Ge_data[:,2]=Ge_restored[1]
                np.savetxt('{}/g00.{}'.format(log_dir,order),Ge_data)

    return 0


if __name__ == "__main__":
    Uc=8
    T=0.04
    prefix_in='bold_Example'
    prefix_out='result'
    max_steps=1e6
    log_steps=1e5
    params={
    "U"         : Uc,               # Coulomb U
    "mu"        : Uc/2.,            # chemical potential
    "beta"      : 1/T,              # inverse temperature
    "Norder"    : 6,                # the maximum perturbation order
    "Maxit"     : max_steps,              # Number of Monte Carlo steps at each iteration
    "log_print" : log_steps,              # time of printing log files
    "Nbath"     :  2,               # don't change this.                           
    "cmpPhysG"  : True,             # Should we compute G00?
    "cmp_hist"  : False,             # Should we compute the histogram?
    "t_measure" : 5,                # How often to make a measurement
    "svd_lmax"  : 20,               # using SVD functions up to cutoff
    "Delta"     : '{}/Deltat.inp'.format(prefix_in),            # Input bath function hybridization
    "g00"       : '{}/PPG.0'.format(prefix_in),            # Input Pusudo Green's function
    "prefixout" : prefix_out,
    "prob_topo" : 0.1,              # probability of topological update
    "prob_tg"   : 0.1,              # probability of global update of time
    "taunum_U"  : 10000,            # number of points for SVD. A lazy but dense grid.
    }

    launch_bold_ctqmc(params)
    
        # profiler = cProfile.Profile()
        # profiler.run('launch_bold_ctqmc(params)')
        # stats = pstats.Stats(profiler)
        # stats.sort_stats('cumtime').print_stats(30)