import numpy as np
from MC_lib_essential import *
# from plot_res import *
import numba
'''
This file is supposed to have several versions of markov chains.
Currently only the propose_new_config is used.
propose_new_config2 can also be used, but should not be better.
About the detailed balance:
P_to_add should be (2*beta**2/(n+1)) when increasing the order by 1 and (n/beta**2/2) when decreasing the order by 1.
but I put a factor of beta outside of the proposing procedure. and add it back in acceptance rate to control the markov chain (you'll see in the main program)


'''
@numba.jit(nopython=True)
def global_flip_spin(dirspin):
    spin=dirspin//2
    dir=dirspin%2
    return (1-spin)*2+dir


@numba.jit(nopython=True)
def weighted_choice(prob_dist):
    r = np.random.random()  
    cum = 0.0
    for i in range(prob_dist.shape[0]):
        cum += prob_dist[i]
        if r < cum:
            return i
    return prob_dist.shape[0] - 1 


@numba.jit(nopython=True)
def propose_new_config(maxorder,minorder, diag,dirspin,tauarray,beta):
    '''
    a new time point is randomly chosen between the period [0,beta)
    And here we neglect the time update without changing the topology.
    '''
    # beta=3# here we don't care the actual temperature since we don't estimate the Phi now. But it is better to have it here.
    # choice = np.random.rand()
    global_flip_prob=0.1
    n=np.shape(diag)[0]//2
    prob_dist=np.array([0.05,0.9,0.05])# the probability distribution for  remove, swap,add This should be tuned.
    #jump=0 means swap. jump=1 means add a hyb. jump=-1 means remove a hyb.
    if n==maxorder:
        c_old=prob_dist[0]+prob_dist[1]        # if at maxmaxorder, we can only remove or swap, hence 2 choices.
        jump = weighted_choice(prob_dist[:2]/c_old)-1
    elif n==minorder:# let's say, the minimum order is 3. order 2 and below are handled by NCA and OCA.
        c_old=prob_dist[1]+prob_dist[2] # if at minorder, we can only add or swap, hence 2 choices.
        jump = weighted_choice(prob_dist[1:]/c_old)
    else:
        c_old=np.sum(prob_dist)# if there is no other issues, we can choose add, remove, or swap.
        jump = weighted_choice(prob_dist)-1
    if n==1:
        jump=1
        c_old=prob_dist[2]# if at order 1, we can only add, hence 1 choice.

    n_new=n+jump# the new order after the update
    if n_new==maxorder:
        c_new=prob_dist[0]+prob_dist[1]# if at maxmaxorder, we can only remove or swap, hence 2 choices.
    elif n_new==minorder:
        c_new=prob_dist[1]+prob_dist[2]# if at minorder, we can only add or swap, hence 2 choices.
    else:
        c_new=np.sum(prob_dist)# if there is no other issues, we can choose add, remove, or swap.
    if n_new==1:
        c_new=prob_dist[2]# if at order 1, we can only add, hence 1 choice.


    if maxorder==minorder:
        jump=0# corner case, just for testing.
        c_old=prob_dist[1]
        c_new=prob_dist[1]
    # proposing a new config
    P_to_add=c_old/c_new# if we have to add or remove, this is the basic ratio. since the prob from n_old to n_new is 1/c_old while the prob from n_new to n_old is 1/c_new.
    # if we swap, the P_to_add will be reset to 1 later.

    if maxorder==minorder and maxorder==1:# for testing only order 1.
        if np.random.rand()<global_flip_prob:
            dirspin=global_flip_spin(dirspin)
        return diag,dirspin,tauarray

    # proposing a new config
    if jump==1:
        # add 1 hyb. Since we are randomly adding new time point from [0,beta). Thus we need an extra array to store the time points.
        newdiag=np.zeros(2*n+2,dtype=np.int64)
        newdirspin=np.zeros(n+1,dtype=np.int64)
        newtauarray=np.zeros(2*n+3,dtype=np.float64)
        # print(newtauarray,tauarray)
        newdirspin[:n]=dirspin
        newtauarray[:2*n+1]=tauarray
        newdiag[:n*2]=diag

        # randomly select the time points
        newt1=np.random.rand()*beta
        newt2=np.random.rand()*beta

        # newtmin=np.min([newt1,newt2])#
        # newtmax=np.max([newt1,newt2])#
        newtmin = newt1 if newt1 < newt2 else newt2
        newtmax = newt1 if newt1 > newt2 else newt2
        newtauarray[2*n+1]=newtmin
        newtauarray[2*n+2]=newtmax
        if newtmin<tauarray[-1]:
            ind1=np.where(tauarray>newtmin)# which points are larger than newtmin
            for i,ver in enumerate(diag):
                if ver>=ind1[0][0]:
                    newdiag[i]=newdiag[i]+1
            newdiag[n*2]=ind1[0][0]
        else:
            newdiag[n*2]=n*2

        if newtmax<tauarray[-1]:    
            ind2=np.where(tauarray>newtmax)   
            for i,ver in enumerate(diag):
                if ver>=ind2[0][0]:
                    newdiag[i]=newdiag[i]+1
            newdiag[n*2+1]=ind2[0][0]+1
        else:
            newdiag[n*2+1]=n*2+1

        newtauarray=np.sort(newtauarray)
        newdirspin[n]=np.random.randint(4)
        # P_to_add*=(2*beta**2/(n+1))# original detailed balance. but at low T this goes to high orders and never go back. 
        P_to_add*=(2*beta/(n+1))# should be (2*beta**2/(n+1)), but I put the beta outside of the proposing procedure. and add it back in acceptance rate to control the markov chain 
    elif jump==-1:
        # remove 1 hyb
        # randomly select which hyb to remove. assume the diag follow our convention.
        hyb_to_remove = np.random.randint(n)
        i1=diag[2*hyb_to_remove]
        i2=diag[2*hyb_to_remove+1]
        newdiag=np.zeros(2*n-2,dtype=np.int64)
        newdirspin=np.zeros(n-1,dtype=np.int64)
        # newtauarray=np.zeros(2*n-2,dtype=float)
        # print('i1,i2',i1,i2)


        newdiag[:hyb_to_remove*2]=diag[:hyb_to_remove*2]
        newdiag[hyb_to_remove*2:]=diag[hyb_to_remove*2+2:]
        newdirspin[:hyb_to_remove]=dirspin[:hyb_to_remove]
        newdirspin[hyb_to_remove:]=dirspin[hyb_to_remove+1:]

        diagind_tobe_removed=np.array([i1,i2])
        newtauarray=np.delete(tauarray, diagind_tobe_removed)
        if newtauarray[0]!=0:
            newtauarray[:-1]-=newtauarray[0]
        ind1=np.where(newdiag>i1)
        ind2=np.where(newdiag>i2)
        newdiag[ind1]=newdiag[ind1]-1
        newdiag[ind2]=newdiag[ind2]-1
        # P_to_add*=(n/beta**2/2)
        P_to_add*=(n/2/beta)#
    else:
        # swap 2 hybs. For this we do not need to update the time points.
        newdiag=diag.copy()
        newdirspin=dirspin.copy()
        newtauarray=tauarray.copy()
        valid=0
        while not valid:
            ver1=np.random.randint(n)# randomly select 2 hybs.
            ver2=np.random.randint(n)
            if ver1!=ver2:# make sure they are not the same hyb. 
                valid=1
            # randomly choose 1 end of each hyb
            ifdagger1=np.random.randint(2)
            ifdagger2=np.random.randint(2)
        newdiag[2*ver1+ifdagger1]=diag[2*ver2+ifdagger2]
        newdiag[2*ver2+ifdagger2]=diag[2*ver1+ifdagger1]
        # after exchanging the diag may not follow our convention.
        # we may re-assign the dirspin randomly. Not sure if this is necessary.  In practice it improves the ergodicity A LOT!!!
        # newdirspin[ver1]=np.random.randint(4)
        # newdirspin[ver2]=np.random.randint(4)

        for i in range(n):
            newdirspin[i]=np.random.randint(4)
        # newdiag,newdirspin=sort_diag(newdiag,newdirspin)
        # while PPconfigs(newdiag,newdirspin)==0:
        #     newdirspin=np.random.randint(4,size=n)


        newdiag,newdirspin=slow_convention(newdiag,newdirspin)
        P_to_add=1
    # diagbackup=newdiag.copy()
    if jump>-1:# jump=-1 is already sorted.
        newdiag,newdirspin=sort_diag(newdiag,newdirspin)
    # if np.array_equal(diagbackup,newdiag)==0 and jump==-1:
        # print('warning! jump={} diag={} diagbackup={} newdiag={}'.format(jump,diag,diagbackup,newdiag))
    # global flip the spin. May help the ergodicity but actually not necessary. It harms the exploration of the diagrams and may improve the exploration of last few configs.
    if np.random.rand()<global_flip_prob:
        newdirspin=global_flip_spin(newdirspin)
    # return newdiag,newdirspin,newtauarray,P_to_add


    if np.random.rand()<P_to_add:# accept the new state with probability P_to_add#and PPconfigs(newdiag,newdirspin)>0
        return newdiag,newdirspin,newtauarray
    else:
        return diag,dirspin,tauarray
    

def propose_new_config2(maxorder,minorder, diag,dirspin,tauarray,beta):

    '''
    propose a new config. Do not check if it is valid.

    Here the measurement is not the topology, but the t.
    a new time point is randomly chosen between the period [0,beta)
    And here we neglect the time update without changing the topology.

    This version of markov chain is less efficient than the previous one, but strictly follows the detailed balance by randomly re-assigning the dirspin.
    '''
    # beta=3# here we don't care the actual temperature since we don't estimate the Phi now. But it is better to have it here.
    choice = np.random.rand()
    global_flip_prob=0.1
    n=np.shape(diag)[0]//2
    #jump=0 means swap. jump=1 means add a hyb. jump=-1 means remove a hyb.
    if n==maxorder:
        if choice<1/2:
            jump=-1
        else:
            jump=0
        c_old=2# if at maxmaxorder, we can only remove or swap, hence 2 choices.
    elif n==minorder:# let's say, the minimum order is 3. order 2 and below are handled by NCA and OCA.
        if choice<1/2:
            jump=0
        else:
            jump=1
        c_old=2# if at minorder, we can only add or swap, hence 2 choices.
    else:
        if choice<1/3:
            jump=1
        elif choice<2/3:
            jump=-1
        else:
            jump=0
        c_old=3# if there is no other issues, we can choose add, remove, or swap.
    if n==1:
        jump=1
        c_old=1# if at order 1, we can only add, hence 1 choice.

    n_new=n+jump# the new order after the update
    if n_new==maxorder:
        c_new=2# if at maxmaxorder, we can only remove or swap, hence 2 choices.
    elif n_new==minorder:
        c_new=2# if at minorder, we can only add or swap, hence 2 choices.
    else:
        c_new=3# if there is no other issues, we can choose add, remove, or swap.
    if n_new==1:
        c_new=1# if at order 1, we can only add, hence 1 choice.
    if maxorder==minorder:
        jump=0# corner case, just for testing.
        c_old=1
        c_new=1
    # proposing a new config
    P_to_add=c_old/c_new# if we have to add or remove, this is the basic ratio. since the prob from n_old to n_new is 1/c_old while the prob from n_new to n_old is 1/c_new.
    # if we swap, the P_to_add will be reset to 1 later.

    if maxorder==minorder and maxorder==1:# for testing only order 1.
        if np.random.rand()<global_flip_prob:
            dirspin=global_flip_spin(dirspin)
        return diag,dirspin,tauarray

    # proposing a new config
    if jump==1:
        # add 1 hyb. Since we are randomly adding new time point from [0,beta). Thus we need an extra array to store the time points.
        newdiag=np.zeros(2*n+2,dtype=int)
        newdirspin=np.zeros(n+1,dtype=int)
        newtauarray=np.zeros(2*n+3,dtype=float)
        # print(newtauarray,tauarray)
        newdirspin[:n]=dirspin
        newtauarray[:2*n+1]=tauarray
        newdiag[:n*2]=diag

        # randomly select the time points
        newt1=np.random.rand()*beta
        newt2=np.random.rand()*beta

        newtmin=np.min([newt1,newt2])#
        newtmax=np.max([newt1,newt2])#
        newtauarray[2*n+1]=newtmin
        newtauarray[2*n+2]=newtmax
        if newtmin<tauarray[-1]:
            ind1=np.where(tauarray>newtmin)# which points are larger than newtmin
            for i,ver in enumerate(diag):
                if ver>=ind1[0][0]:
                    newdiag[i]=newdiag[i]+1
            newdiag[n*2]=ind1[0][0]
        else:
            newdiag[n*2]=n*2

        if newtmax<tauarray[-1]:    
            ind2=np.where(tauarray>newtmax)   
            for i,ver in enumerate(diag):
                if ver>=ind2[0][0]:
                    newdiag[i]=newdiag[i]+1
            newdiag[n*2+1]=ind2[0][0]+1
        else:
            newdiag[n*2+1]=n*2+1

        newtauarray=np.sort(newtauarray)
        # newdirspin[n]=np.random.randint(4)
        newdirspin=np.random.randint(4,size=n+1)
        # P_to_add*=(2*beta**2/(n+1))# original detailed balance. but at low T this goes to high orders and never go back. 
        P_to_add*=(2*beta/(n+1))#
    elif jump==-1:
        # remove 1 hyb
        # randomly select which hyb to remove. assume the diag follow our convention.
        hyb_to_remove = np.random.randint(n)
        i1=diag[2*hyb_to_remove]
        i2=diag[2*hyb_to_remove+1]
        newdiag=np.zeros(2*n-2,dtype=int)
        newdirspin=np.zeros(n-1,dtype=int)
        # newtauarray=np.zeros(2*n-2,dtype=float)
        # print('i1,i2',i1,i2)


        newdiag[:hyb_to_remove*2]=diag[:hyb_to_remove*2]
        newdiag[hyb_to_remove*2:]=diag[hyb_to_remove*2+2:]
        newdirspin[:hyb_to_remove]=dirspin[:hyb_to_remove]
        newdirspin[hyb_to_remove:]=dirspin[hyb_to_remove+1:]

        diagind_tobe_removed=np.array([i1,i2])
        newtauarray=np.delete(tauarray, diagind_tobe_removed)
        if newtauarray[0]!=0:
            newtauarray[:-1]-=newtauarray[0]
        ind1=np.where(newdiag>i1)
        ind2=np.where(newdiag>i2)
        newdiag[ind1]=newdiag[ind1]-1
        newdiag[ind2]=newdiag[ind2]-1
        newdirspin=np.random.randint(4,size=n-1)
        # P_to_add*=(n/beta**2/2)
        P_to_add*=(n/2/beta)#
    else:
        # swap 2 hybs. For this we do not need to update the time points.
        newdiag=diag.copy()
        newdirspin=dirspin.copy()
        newtauarray=tauarray.copy()
        valid=0
        while not valid:
            ver1=np.random.randint(n)# randomly select 2 hybs.
            ver2=np.random.randint(n)
            if ver1!=ver2:# make sure they are not the same hyb. 
                valid=1
            # randomly choose 1 end of each hyb
            ifdagger1=np.random.randint(2)
            ifdagger2=np.random.randint(2)
        newdiag[2*ver1+ifdagger1]=diag[2*ver2+ifdagger2]
        newdiag[2*ver2+ifdagger2]=diag[2*ver1+ifdagger1]


        # after exchanging the diag may not follow our convention.
        # we may re-assign the dirspin randomly. Not sure if this is necessary.  In practice it improves the ergodicity A LOT!!!
        # newdirspin[ver1]=np.random.randint(4)
        # newdirspin[ver2]=np.random.randint(4)


        newdirspin=np.random.randint(4,size=n)
        # newdiag,newdirspin=sort_diag(newdiag,newdirspin)
        # while PPconfigs(newdiag,newdirspin)==0:
        #     newdirspin=np.random.randint(4,size=n)


        newdiag,newdirspin=slow_convention(newdiag,newdirspin)
        P_to_add=1
    newdiag,newdirspin=sort_diag(newdiag,newdirspin)
    # global flip the spin. May help the ergodicity but actually not necessary. It harms the exploration of the diagrams and may improve the exploration of last few configs.
    # if np.random.rand()<global_flip_prob:
    #     newdirspin=global_flip_spin(newdirspin)
    # return newdiag,newdirspin,newtauarray,P_to_add


    if np.random.rand()<P_to_add:# accept the new state with probability P_to_add#and PPconfigs(newdiag,newdirspin)>0
        return newdiag,newdirspin,newtauarray
    else:
        return diag,dirspin,tauarray
    
