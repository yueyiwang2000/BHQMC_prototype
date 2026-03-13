import numpy as np
import itertools
from collections import Counter
import matplotlib.pyplot as plt
from collections import Counter
import numba

'''
This file contains some essential tools for the bold_ctqmc project.
'''
#---------basic small functions----------

def lexicographic_smaller(arr1,arr2):
    n=np.shape(arr1)[0]
    for i in np.arange(n):
        if arr1[i]<arr2[i]:
            return -1
        elif arr1[i]>arr2[i]:
            return 1
    return 0

def custom_sort_key(item):
    diag= item[0]  
    # return len(diag)
    return (len(diag), diag)   
  
def custom_sort_key_2(item):
    diag, dirspin = item[0]  
    return (len(diag), tuple(diag), tuple(dirspin))  

def smallest_state(state):
    '''
    given a PP state, rotate it to the lexicalgraphicallysmallest state.
    '''
    n2=np.shape(state)[0]
    beststate=state
    ind=(np.arange(n2)+1)%n2
    for i in np.arange(n2-1):
        state=state[ind]
        if lexicographic_smaller(state,beststate)==-1:
            beststate=state
    return beststate

@numba.jit(nopython=True)
def pair(a):
    if a%2==0:
        return a+1
    else:
        return a-1

@numba.jit(nopython=True)
def slow_convention(diag,dirspin):
    # newdirspin=dirspin.copy()
    for i in np.arange(len(diag)//2):
        if diag[2*i]>diag[2*i+1]:
            diag[2*i],diag[2*i+1]=diag[2*i+1],diag[2*i]
            dirspin[i]=pair(dirspin[i])
    return diag,dirspin

@numba.jit(nopython=True)
def sort_diag(diag,dirspin):
    # n=np.shape(diag)[0]//2
    # newdiag=np.zeros_like(diag)
    # newdirspin=np.zeros_like(dirspin)
    ind=np.argsort(diag[::2])
    diag[::2]=diag[ind*2]
    diag[1::2]=diag[ind*2+1]
    dirspin=dirspin[ind]
    return diag,dirspin



def unpack_config(visited_diags):
    PPnum=0
    unpacked_diags = [(np.array(diag), np.array(dirspin)) for diag, dirspin in visited_diags]
    for diag, dirspin in unpacked_diags:
        PPnum+=PPconfigs(diag,dirspin)
    return int(PPnum)


#-----complicated functions, currently in use----------

# signs
def sign_anticommutator(diag,dirspin,PPnum=1):
    '''
    Another source of sign is the anticommutator. Basically:
    //  1=|0> 2=|up> 3=|dn> 4=|2>
    //  c^+_up|0>=|up> =>  F[0,1]=2
    //  c^+_up|dn>=|2> =>  F[0,3]=4
    //  c_up|up>=|0>   =>  F[1,2]=1
    //  c_up|2> = |dn> =>  F[1,4]=3
    //  c^+_dn|0>=|dn> =>  F[2,1]=3
    //  c^+_dn|up>=-|2> => F[2,2]=4    Here is the minus sign!
    //  c_dn|dn>=|0>    => F[3,3]=1
    //  c_dn|2> =-|up>  => F[3,4]=2    Here is the minus sign!
    To conclude, only down spin hybridization has minus sign.
    And, if a topo*dirspin allows 2 PPs, all of its hybs must have the same spin.
    '''
    if PPnum==2:
        return 1# if 2 PPs, all minus signs cancel out. See Notes!!!
    else:
        # same as PPnum, but now we need to figure out the pseudo here.
        PPnum=0
        spin=np.zeros(2)#up,dn
        pseudos=np.zeros((len(diag),2))# means number of up and dn.
        diagind=np.argsort(diag)
        sign=1
        for i in np.arange(len(diag)):# go over all PP propagators. start with [0,0]
            hybind=diagind[i]//2# which hyb does the ith point belong to?
            hybsec=diagind[i]%2# is it a bigger or smaller number in this pair? 0=smaller, 1=bigger
            current_spin=dirspin[hybind]//2# which spin does this delta carry? 0=up, 1=dn
            pseudos[i]=spin
            if hybsec+dirspin[hybind]%2==1:
                # hybsec=0, dirspin[hybind]%2=1; this point is smaller number and the hyb is big->small;
                # hybsec=1, dirspin[hybind]%2=0. this point is bigger number and the hyb is small->big.
                # anyways, the hyb is giving a spin to the current point.
                spin[current_spin]+=1# add one to the spin.
            else:
                # hybsec=0, dirspin[hybind]%2=0; this point is smaller number and the hyb is small->big;
                # hybsec=1, dirspin[hybind]%2=1. this point is bigger number and the hyb is big->small.
                # anyways, the hyb is taking away a spin from the current point.
                spin[current_spin]-=1# subtract one from the spin.
            
        # double check if the pseudos is valid.
        # upchannel=max(pseudos[:,0])-min(pseudos[:,0])
        # dnchannel=max(pseudos[:,1])-min(pseudos[:,1])
        # if upchannel>=2 or dnchannel>=2:
        #     print('ERROR! pseudos is not valid! PPs=0',diag,dirspin,pseudos)
        #     return 0
        pseudos[:,0]=pseudos[:,0]-min(pseudos[:,0])
        pseudos[:,1]=pseudos[:,1]-min(pseudos[:,1])
        for i in np.arange(len(diag)):
            if pseudos[i,0]==1 and pseudos[i,1]==0 and pseudos[(i+1)%len(diag),0]==1 and pseudos[(i+1)%len(diag),1]==1:#c^+_dn |up>=-|2>
                sign*=-1
                # print('found c^+_dn |up>=-|2>')
            if pseudos[i,0]==1 and pseudos[i,1]==1 and pseudos[(i+1)%len(diag),0]==1 and pseudos[(i+1)%len(diag),1]==0:# c_dn|2> =-|up>
                sign*=-1
                # print('found c_dn|2> =-|up>')
    return sign

def perm_evenodd(perm):
    '''
    return 1 if perm is even, -1 if odd.  This is the first part of the sign.
    '''
    inversions = np.sum((perm[:, None] > perm[None, :]) & (np.arange(len(perm))[:, None] < np.arange(len(perm))[None, :]))
    return 1 if inversions%2==0 else -1

# unique reps and symmetry factor
def quickrotate2(diag,dirspin):
    '''
    rotate the diag and dirspin together, if the diag follows the convention.
    this function rotate a topology {(a_i,b_i)} and the corresponding dirspin quickly if it follows the convention:
    a_i<b_i for any i.
    a_i<a_j for i<j.
    '''
    n=np.shape(diag)[0]//2
    ifvalid=1
    for i in np.arange(n):# check if the input follow the convention
        if diag[2*i]>diag[2*i+1]:
            print('topology invalid!',diag)
            return 0
        if i>0 and diag[2*i]<diag[2*i-2]:
            print('topology invalid!',diag)
            return 0
    # (0 b1) (a2b2) (a3b3) (a4b4)....
    # from a2b2 and later, we just subtract all number by one. the point is the first pair will be (b1-1,2n-1) and we should insert it to the proper place. Once numbers from 0 to b1-1-1 are all filled, it is time to put +2*(1-ifmet).
    diag2=np.zeros_like(diag)
    dirspin2=np.zeros_like(dirspin)
    b1=diag[1]
    if_filled=np.zeros_like(diag)
    ifmet=0
    i=0
    if b1==1:# a corner case for non-skeleton.
        ifmet=1
        diag2[0]=0
        diag2[1]=2*n-1
        dirspin2[0]=pair(dirspin[0])
        i+=1
    while (i <n):

        
        diag2[2*i]=diag[2*i+2*(1-ifmet)]-1
        diag2[2*i+1]=diag[2*i+2*(1-ifmet)+1]-1
        dirspin2[i]=dirspin[i+1-ifmet]
        if ifmet==0:
            if_filled[diag[2*i+2*(1-ifmet)]-1]=1
            if_filled[diag[2*i+2*(1-ifmet)+1]-1]=1
        if np.sum(if_filled[:b1-1])==b1-1 and ifmet==0:
            ifmet=1
            diag2[2*i+2]=b1-1
            diag2[2*i+3]=2*n-1
            dirspin2[i+1]=pair(dirspin[0])# direction changed. from (0,b1) to (b1-1,2n-1), these two numbers are swapped.
            i+=1
        i+=1

    # print('before rotate:',topo)
    # print('after rotate: ',topo2)
    return diag2,dirspin2

def best_rotation_config(diag,dirspin):
    '''
    rotate the diag and dirspin to the lexicographically smallest form. if diags are the same, then compare dirspin.
    This gives the overall symmetry factor, which is from numbers of reps of topology*dirspin.

    THIS GIVES THE SYMMETRY FACTOR OF CONFIGURATION=TOPOLOGY*DIRSPIN. 

    Currently our algorithm does not care the symmetry factor. Essentially this function does not have to be used.
    However, when we want to have the histogram of different topologies, this function is useful.
    '''
    twon=np.shape(diag)[0]
    bestdiag=diag
    bestdirspin=dirspin
    sfc_counter=Counter()
    sfc_counter[(tuple(diag), tuple(dirspin))]+=1
    for i in np.arange(twon-1):
        # print(topo)
        diag,dirspin=quickrotate2(diag,dirspin)
        
        # also, rotate the dirspin.
        ifdiagsmaller=lexicographic_smaller(diag,bestdiag)
        sfc_counter[(tuple(diag), tuple(dirspin))]+=1
        # print(diag,dirspin)
        if ifdiagsmaller==-1:
            bestdiag=diag
            bestdirspin=dirspin
        elif ifdiagsmaller==0:
            #TBD: update the dirspin according to the rotation. it is not as simple as the rotation of pseudo.
            # bestpseudo=pseudos[indicesbest]
            ifdirspinsmaller=lexicographic_smaller(dirspin,bestdirspin)
            if ifdirspinsmaller==-1:
                bestdirspin=dirspin
                # sfc+=1 
    # print(sfc_counter)
    sfc=twon//len(sfc_counter)
    # print(bestdiag,bestdirspin)
    return bestdiag,bestdirspin,sfc# 


@numba.jit(nopython=True)
def check_skeleton_final(current_topo):
    '''
    a serious check which kills all non-skeletons. The performance is not so great as check_skeleton_simple so don't use it frequently.
    idea: imagine you could give all PP propagators a momentum. if any 2 of these PP momenta are the same the diagram is nonskeleton.
    '''
    order=np.shape(current_topo)[0]//2
    momenta=np.zeros((2*order,order))
    momentum=np.zeros(order)
    indices=np.argsort(current_topo)
    for i in np.arange(2*order):# all propagators
        #indices[i]//2 means the index of coming in/going out hybridyzation. +1 means coming in, -1 means going out.
        momentum[indices[i]//2]-=((indices[i]%2)*2-1)
        # print(momentum)
        momenta[i]=momentum
    # print(momenta)
    # unique_rows = np.unique(momenta, axis=0)
    # has_duplicates = unique_rows.shape[0] != momenta.shape[0]
    has_duplicates = False
    for i in range(2*order):
        for j in range(i+1, 2*order):
            # Check if two momentum arrays are identical
            identical = True
            for k in range(order):
                if momenta[i, k] != momenta[j, k]:
                    identical = False
                    break
            if identical:
                has_duplicates = True
                break
        if has_duplicates:
            break
    return 1-has_duplicates


# # PP configs
@numba.jit(nopython=True)
def PPconfigs(diag, dirspin):
    '''
    Check if the current configuration=diag*dirspin is valid and gives how many PP configs are allowed.
    Numba-accelerated version.
    '''
    # Initialize counters and index
    n = len(diag)
    spin = np.zeros(2, dtype=np.int32)
    spinmax = np.zeros(2, dtype=np.int32)
    spinmin = np.zeros(2, dtype=np.int32)
    
    # Create sorted indices
    diagind = np.argsort(diag)
    
    # Process each point
    for i in range(n):
        idx = diagind[i]
        hybind = idx // 2  # which hyb this point belongs to
        hybsec = idx % 2   # is it a bigger or smaller number in this pair
        current_spin = dirspin[hybind] // 2  # which spin (up=0, down=1)
        
        # Determine if adding or removing spin
        if (hybsec + dirspin[hybind] % 2) == 1:
            # Adding spin
            spin[current_spin] += 1
            if spin[current_spin] > spinmax[current_spin]:
                spinmax[current_spin] = spin[current_spin]
        else:
            # Removing spin
            spin[current_spin] -= 1
            if spin[current_spin] < spinmin[current_spin]:
                spinmin[current_spin] = spin[current_spin]
        
        # Early termination for invalid configuration
        if spinmax[current_spin] - spinmin[current_spin] > 1:
            return 0
    
    # Calculate PP configurations
    upchannel = max(2 - (spinmax[0] - spinmin[0]), 0)
    dnchannel = max(2 - (spinmax[1] - spinmin[1]), 0)
    
    return upchannel * dnchannel


def PPstates(diag,dirspin):
    '''
    check if the current configuration=diag*dirspin is valid and gives all PP states.

    This function should be accelerated.
    '''
    PPnum=0
    spin=np.zeros(2)#up,dn
    allspinup=np.zeros(len(diag))
    allspindn=np.zeros(len(diag))
    diagind=np.argsort(diag)
    spinmax=np.zeros(2)
    spinmin=np.zeros(2)
    states=-np.ones((2,len(diag)),dtype=int)# -1 means not selected yet.
    for i in np.arange(len(diag)):# go over all PP propagators. start with [0,0]
        hybind=diagind[i]//2# which hyb does the ith point belong to?
        hybsec=diagind[i]%2# is it a bigger or smaller number in this pair? 0=smaller, 1=bigger
        current_spin=dirspin[hybind]//2# which spin does this delta carry? 0=up, 1=dn
        if hybsec+dirspin[hybind]%2==1:
            # hybsec=0, dirspin[hybind]%2=1; this point is smaller number and the hyb is big->small;
            # hybsec=1, dirspin[hybind]%2=0. this point is bigger number and the hyb is small->big.
            # anyways, the hyb is giving a spin to the current point.
            spin[current_spin]+=1# add one to the spin.

            if spin[current_spin]>spinmax[current_spin]:
                spinmax[current_spin]=spin[current_spin]
        else:
            # hybsec=0, dirspin[hybind]%2=0; this point is smaller number and the hyb is small->big;
            # hybsec=1, dirspin[hybind]%2=1. this point is bigger number and the hyb is big->small.
            # anyways, the hyb is taking away a spin from the current point.
            spin[current_spin]-=1# subtract one from the spin.

            if spin[current_spin]<spinmin[current_spin]:
                spinmin[current_spin]=spin[current_spin]
        allspinup[i]=spin[0]
        allspindn[i]=spin[1]
        if spinmax[current_spin]-spinmin[current_spin]>1:
            return 0
        # print(dirspin[hybind]%2,hybsec,current_spin,spin) 
    upchannel=max(2-(spinmax[0]-spinmin[0]),0)
    dnchannel=max(2-(spinmax[1]-spinmin[1]),0)
    PPnum=upchannel*dnchannel
    allspinup=allspinup-np.min(allspinup)
    allspindn=allspindn-np.min(allspindn)
    states[0]=allspinup+allspindn*2
    if dnchannel>1:
        states[1]=allspinup+allspindn*2+2
    elif upchannel>1:
        states[1]=allspinup+allspindn*2+1
    # print('PPnum=',PPnum,'upmax=',upmax,'upmin=',upmin,'dnmax=',dnmax,'dnmin=',dnmin)

    return PPnum,states


#---------- functions below are not used, but kept for future reference.----------


def best_rotation_diag(diag,dirspin):
    '''
    rotate the diag and dirspin to the lexicographically smallest form. if diags are the same, then compare dirspin.
    This should be only used for the testing code of markov chain at the beginning.
    THIS GIVES THE SYMMETRY FACTOR OF TOPOLOGY. BUT NOT THE CONFIGURATION. not used. in bold_ctqmc, we use best_rotation_config instead.
    '''
    twon=np.shape(diag)[0]
    bestdiag=diag
    bestdirspin=dirspin
    sfc_counter=Counter()
    sfc_counter[tuple(diag)]+=1
    for i in np.arange(twon-1):
        # print(topo)
        diag,dirspin=quickrotate2(diag,dirspin)
        
        # also, rotate the dirspin.
        ifdiagsmaller=lexicographic_smaller(diag,bestdiag)
        sfc_counter[tuple(diag)]+=1
        if ifdiagsmaller==-1:
            bestdiag=diag
            bestdirspin=dirspin
        elif ifdiagsmaller==0:
            #TBD: update the dirspin according to the rotation. it is not as simple as the rotation of pseudo.
            # bestpseudo=pseudos[indicesbest]
            ifdirspinsmaller=lexicographic_smaller(dirspin,bestdirspin)
            if ifdirspinsmaller==-1:
                bestdirspin=dirspin
                # sfc+=1 
    sfc=twon//len(sfc_counter)
    # print(bestdiag,bestdirspin)
    return bestdiag,bestdirspin,sfc# 



def symfactor_diagpseudo(diag,PPstates):
    '''
    given a diag and its corresponding PP states, return the symmetry factor.
    This is not used. But should give the same symmetry factor as best_rotation_config.
    '''
    twon=np.shape(diag)[0]
    bestdiag=diag
    sfc_counter=Counter()
    sfc_counter[(tuple(diag), tuple(PPstates))]+=1
    now_PPstates=PPstates
    dirspin=np.zeros(twon//2,dtype=int)
    int_PPstates=np.zeros(twon,dtype=int)
    for i in np.arange(twon-1):
        # print(topo)
        diag,dirspin=quickrotate2(diag,dirspin)
        ind=(np.arange(twon)+1)%twon
        # int_PPstates[0:-1]=now_PPstates[1:]#int_PPstates is just a container.
        # int_PPstates[-1]=now_PPstates[0]
        now_PPstates=now_PPstates[ind]
        # print(diag,now_PPstates)
        # also, rotate the dirspin.
        # ifdiagsmaller=lexicographic_smaller(diag,bestdiag)
        sfc_counter[(tuple(diag), tuple(now_PPstates))]+=1
        # if ifdiagsmaller==-1:
        #     bestdiag=diag
        #     bestdirspin=dirspin
        # elif ifdiagsmaller==0:
        #     #TBD: update the dirspin according to the rotation. it is not as simple as the rotation of pseudo.
        #     # bestpseudo=pseudos[indicesbest]
        #     ifdirspinsmaller=lexicographic_smaller(dirspin,bestdirspin)
        #     if ifdirspinsmaller==-1:
        #         bestdirspin=dirspin
                # sfc+=1 
    # print(sfc_counter)
    sfc=twon//len(sfc_counter)
    # print(bestdiag,bestdirspin)
    return sfc# 

def sgn_m_elements(diag, cpseudo,Dlt):
    """
    translate the C++ code. should do the same thing as sign_anticommutator.
    """
    n_order = np.shape(diag)[0]//2
    two_n = 2 * n_order
    sgn_mm = 1
    
    for j in range(n_order):
        a, b = diag[2*j], diag[2*j+1]
        
        if a > b:
            a, b = b, a
        
        ii = [
            (a - 1 + two_n) % two_n,
            a,
            (b - 1 + two_n) % two_n,
            b
        ]
        
        mm = [cpseudo[ii[0]], cpseudo[ii[1]], 
              cpseudo[ii[2]], cpseudo[ii[3]]]
        
        dlt = Dlt[mm[0], mm[1], mm[2], mm[3]]
        # print(a,b,mm,dlt)
        sgn_mm *= np.sign(dlt)
    
    return sgn_mm


def PPconfigsold(diag,dirspin):
    '''
    check if the current configuration=diag*dirspin is valid and gives how many PP configs are allowed.

    This function should be accelerated. currently it is not used. Use the numba-accelerated version instead.
    '''
    PPnum=0
    spin=np.zeros(2)#up,dn
    diagind=np.argsort(diag)
    spinmax=np.zeros(2)
    spinmin=np.zeros(2)
    for i in np.arange(len(diag)):# go over all PP propagators. start with [0,0]
        hybind=diagind[i]//2# which hyb does the ith point belong to?
        hybsec=diagind[i]%2# is it a bigger or smaller number in this pair? 0=smaller, 1=bigger
        current_spin=dirspin[hybind]//2# which spin does this delta carry? 0=up, 1=dn
        if hybsec+dirspin[hybind]%2==1:
            # hybsec=0, dirspin[hybind]%2=1; this point is smaller number and the hyb is big->small;
            # hybsec=1, dirspin[hybind]%2=0. this point is bigger number and the hyb is small->big.
            # anyways, the hyb is giving a spin to the current point.
            spin[current_spin]+=1# add one to the spin.
            if spin[current_spin]>spinmax[current_spin]:
                spinmax[current_spin]=spin[current_spin]
        else:
            # hybsec=0, dirspin[hybind]%2=0; this point is smaller number and the hyb is small->big;
            # hybsec=1, dirspin[hybind]%2=1. this point is bigger number and the hyb is big->small.
            # anyways, the hyb is taking away a spin from the current point.
            spin[current_spin]-=1# subtract one from the spin.
            if spin[current_spin]<spinmin[current_spin]:
                spinmin[current_spin]=spin[current_spin]
        if spinmax[current_spin]-spinmin[current_spin]>1:
            return 0
    upchannel=max(2-(spinmax[0]-spinmin[0]),0)
    dnchannel=max(2-(spinmax[1]-spinmin[1]),0)
    PPnum=upchannel*dnchannel
    return PPnum


def Next_skeleton(maxorder,diag,dirspin,minorder=3):
    '''
    add 1 hyb/remove 1 hyb/swap 2 hybs. Note: after this operation it is not guaranteed to follow the convention.
    Not used. look at the markov chain functions in Markov_Chains.py.
    '''
    # randomly select to add/remove/swap 1 hyb.
    n=np.shape(diag)[0]//2
    maxmaxorder=maxorder# even though diags above maxorder is not counted, we still allowe higher order diags as intermediate states to improve ergodicity.

    # minorder=4
    choice = np.random.rand()
    if n==maxmaxorder:
        if choice<1/2:
            jump=-1
        else:
            jump=0
    elif n==minorder:# let's say, the minimum order is 3. order 2 and below are handled by NCA and OCA.
        if choice<1/2:
            jump=0
        else:
            jump=1
    else:
        if choice<1/3:
            jump=1
        elif choice<2/3:
            jump=-1
        else:
            jump=0
    if maxmaxorder==minorder:
        jump=0
    # print('current order=',n,'jump=',jump)
    if jump==1:
        # add 1 hyb
        newdiag=np.zeros(2*n+2,dtype=int)
        newdirspin=np.zeros(n+1,dtype=int)
        i1=np.random.rand()*2*n
        i2=np.random.rand()*2*n
        imin=np.min([i1,i2])
        imax=np.max([i1,i2])
        newdiag[:n*2]=diag
        newdiag[n*2]=imin+1
        newdiag[n*2+1]=imax+2
        ind1=np.where(diag>imin)
        ind2=np.where(diag>imax)
        newdiag[ind1]=newdiag[ind1]+1
        newdiag[ind2]=newdiag[ind2]+1
        # randomly select the spin and direction among 0 and 1.
        newdirspin[n]=np.random.randint(4)

        # then, rotate it to the lexicographically smallest form.
    elif jump==-1:
        # remove 1 hyb
        # randomly select which hyb to remove. assume the diag follow our convention.
        hyb_to_remove = np.random.randint(n)
        i1=diag[2*hyb_to_remove]
        i2=diag[2*hyb_to_remove+1]
        newdiag=np.zeros(2*n-2,dtype=int)
        newdirspin=np.zeros(n-1,dtype=int)

        newdiag[:hyb_to_remove*2]=diag[:hyb_to_remove*2]
        newdiag[hyb_to_remove*2:]=diag[hyb_to_remove*2+2:]
        newdirspin[:hyb_to_remove]=dirspin[:hyb_to_remove]
        newdirspin[hyb_to_remove:]=dirspin[hyb_to_remove+1:]
        ind1=np.where(newdiag>i1)
        ind2=np.where(newdiag>i2)
        newdiag[ind1]=newdiag[ind1]-1
        newdiag[ind2]=newdiag[ind2]-1
    else:
        # swap 2 hybs
        newdiag=diag.copy()
        newdirspin=dirspin.copy()
        valid=0
        while not valid:
            ver1=np.random.randint(n)# randomly select 2 hybs.
            ver2=np.random.randint(n)
            if ver1!=ver2:# make sure they are not the same hyb. 
                valid=1
            ifdagger1=np.random.randint(2)
            ifdagger2=np.random.randint(2)
        # make sure in every connection (a,b), a<b.
        # newdiag[ver2]=diag[ver1]
        # newdiag[ver1]=diag[ver2]
        newdiag[2*ver1+ifdagger1]=diag[2*ver2+ifdagger2]
        newdiag[2*ver2+ifdagger2]=diag[2*ver1+ifdagger1]
        newdiag,newdirspin=slow_convention(newdiag,newdirspin)

    newdiag,newdirspin=sort_diag(newdiag,newdirspin)
    # print(newdiag,newdirspin)
    # newdiag,newdirspin=best_rotation2(newdiag,newdirspin)
    # print(newdiag,newdirspin)
    return newdiag,newdirspin


if __name__ == "__main__":
    # diag=np.array([0,1])
    # dirspin=np.array([2])
    diag=np.array([0, 3, 1, 6, 2, 5, 4, 7])
    dirspin=np.array([1, 3, 2, 1])
    dirspin2=np.array([0, 1, 0, 0])
    # states=np.array([1, 3, 1, 3, 1, 3])
    # print(PPstates(diag,dirspin))
    print(best_rotation_config(diag,dirspin2)[2])
    # print(symfactor_diagpseudo(diag,states))