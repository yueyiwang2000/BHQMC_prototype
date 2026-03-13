import numpy as np
import matplotlib.pyplot as plt
# from scipy.sparse.linalg import svds
import numba
'''
analytical solution for the NCA and OCA self-energy. partly translated from C++ code.

definition of Nds: in c++code:
  Array<double,2> Nds(Nbath,Npseudo);
  int up=0;
  int dn=1;
  Nds(up,0)=0;
  Nds(up,1)=1;
  Nds(up,2)=0;
  Nds(up,3)=1;
  Nds(dn,0)=0;
  Nds(dn,1)=0;
  Nds(dn,2)=1;
  Nds(dn,3)=1;

  basically, it is the occupancy of the given bath state in all PP states. 
'''

def NCA(Gm,delta,beta,ifplot=False):
    Sm=np.zeros_like(Gm)
    G=np.zeros_like(delta)# this one is electron Green's function but not PP green's function
    Sm[0]=Gm[2]*delta[1,::-1]+Gm[1]*delta[0,::-1]
    Sm[1]=Gm[3]*delta[1,::-1]+Gm[0]*delta[0]
    Sm[2]=Gm[3]*delta[0,::-1]+Gm[0]*delta[1]
    Sm[3]=Gm[2]*delta[0]+Gm[1]*delta[1]
    Q=np.sum(Gm[:,-1])# for electron physical quantities we have to normalize by Q. But PP we don't need to.
    # print(Q)
    G[0]=(Gm[3]*Gm[2,::-1]+Gm[1]*Gm[0,::-1])/Q# +Gm[3]*Gm[1,::-1]+Gm[2]*Gm[0,::-1] 
    G[1]=(Gm[3]*Gm[1,::-1]+Gm[2]*Gm[0,::-1])/Q# +Gm[3]*Gm[2,::-1]+Gm[1]*Gm[0,::-1]
    Phi=0
    taunum=np.shape(Gm)[1]
    for i in range(taunum):
        res=Gm[2,i]*Gm[3,taunum-1-i]*delta[1,i]+Gm[1,i]*Gm[3,taunum-1-i]*delta[1,taunum-1-i]+Gm[0,i]*Gm[1,taunum-1-i]*delta[0,i]+Gm[0,i]*Gm[2,taunum-1-i]*delta[1,i]
        if i==0 or i==taunum-1:
            res=res*0.5
        Phi+=res
    Phi=Phi*beta/(taunum-1)

    # Phi=np.sum(Gm[2]*Gm[3,::-1]*delta[1]+Gm[1]*Gm[3,::-1]*delta[1,::-1]+Gm[0]*Gm[1,::-1]*delta[0]+Gm[0]*Gm[2,::-1]*delta[1])*beta/(np.shape(Gm)[1]-1)
    # if ifplot:
    #     plt.plot(Sm[0],label='Sm[0]')
    #     plt.plot(Sm[1],label='Sm[1]')
    #     plt.plot(Sm[2],label='Sm[2]')
    #     plt.plot(Sm[3],label='Sm[3]')
    #     plt.legend()
    #     plt.show()
    return Sm,G,Phi


def W_NCA(Gm, Delta, beta,Nds):# 
    Ds = np.array([0, 1, 0, 1], dtype=int)
    states = np.array([[0, 1],
                       [0, 2],
                       [2, 3],
                       [1, 3]], dtype=int)# 4 diagrams and each diagram has 2 PP states.
    Nt = Gm.shape[1]
    Npseudo = Gm.shape[0]
    Nbath = Delta.shape[0]
    Sm  = np.zeros((Npseudo, Nt), dtype=Gm.dtype)
    G00 = np.zeros((Nbath, Nt), dtype=Gm.dtype)
    F00 = np.zeros((Nbath, Nt), dtype=Gm.dtype)
    Q=np.sum(Gm[:,-1])
    dh = beta / (Nt - 1)
    Phi_tot = 0.0
    Nt_times_4 = Nt * 4
    for ii in range(Nt_times_4):
        id = ii // Nt     
        it = ii % Nt

        s = Ds[id]

        G1 = Gm[ states[id, 0], it ]
        G2 = Gm[ states[id, 1], Nt - 1 - it ]
        Dl = Delta[s, it]

        Sm[ states[id, 0], Nt - 1 - it ] += Dl * G2
        Sm[ states[id, 1], it ] += Dl * G1

        G00[s, Nt - 1 - it] += G1 * G2
        # F00(s,Nt-1-it)  += G1*G2*Nds(1-s,states[id][0]);
        F00[s, Nt - 1 - it]  += G1*G2*Nds[1-s,states[id,0]]
        weight = 0.5 if (it == 0 or it == Nt - 1) else 1.0
        Phi_tot += (G1 * G2 * Dl) * dh * weight

    return Sm, G00/Q,Phi_tot,  F00/Q

@numba.njit
def W_OCAP(tau, Gm, Delta):
    '''
    Here the trick is to rotate the diagram is all 4 possible ways. and always cut the Gm(beta-t3)
    '''
    Ds = np.array([[0, 1],
                   [1, 0]], dtype=np.int64)
    states = np.array([[2, 0, 1, 3],
                       [1, 0, 2, 3]], dtype=np.int64)

    Nt = Gm.shape[1]          
    dh = (tau[-1] - tau[0]) / (tau.size - 1)  

    Npseudo = Gm.shape[0]
    Smc = np.zeros((Nt, Npseudo), dtype=np.float64)

    for it3 in range(Nt):
        for id in range(2):
            Smw = np.zeros(4, dtype=Gm.dtype)
            for it2 in range(it3 + 1):
                if it2 == 0 and it3 == 0:
                    continue
                dSmw = np.zeros(4, dtype=Gm.dtype)
                for it1 in range(it2 + 1):
                    if it1 == 0 and it2 == 0:
                        continue
                    dx = dh
                    if it1 == 0 or it1 == it2:
                        dx = 0.5 * dh
                    it1_it3 = Nt - 1 - (it3 - it1)
                    dSmw[3] += dx * Gm[states[id, 0], it1] * Gm[states[id, 1], it2 - it1] * Delta[Ds[id, 1], it3 - it1]
                    dSmw[0] += dx * Gm[states[id, 1], it1] * Gm[states[id, 2], it2 - it1] * Delta[Ds[id, 0], it1_it3]
                    dSmw[1] += dx * Gm[states[id, 2], it1] * Gm[states[id, 3], it2 - it1] * Delta[Ds[id, 1], it1_it3]
                    dSmw[2] += dx * Gm[states[id, 3], it1] * Gm[states[id, 0], it2 - it1] * Delta[Ds[id, 0], it3 - it1]
                dy = dh
                if it2 == 0 or it2 == it3:
                    dy = 0.5 * dh
                m_t2 = Nt - 1 - it2
                Smw[3] += dy * dSmw[3] * Gm[states[id, 2], it3 - it2] * Delta[Ds[id, 0], it2]
                Smw[0] += dy * dSmw[0] * Gm[states[id, 3], it3 - it2] * Delta[Ds[id, 1], it2]
                Smw[1] += dy * dSmw[1] * Gm[states[id, 0], it3 - it2] * Delta[Ds[id, 0], m_t2]
                Smw[2] += dy * dSmw[2] * Gm[states[id, 1], it3 - it2] * Delta[Ds[id, 1], m_t2]
            Smc[it3, states[id, 0]] += Smw[0]
            Smc[it3, states[id, 1]] += Smw[1]
            Smc[it3, states[id, 2]] += Smw[2]
            Smc[it3, states[id, 3]] += Smw[3]

    Sm = Smc.T.copy()
    return Sm


@numba.njit
def P_OCAP(tau, Gm, Delta,Nds):#, Nds
    '''
    This old seems correct, with better numerical accuracy
    '''
    Ds = np.array([[0, 1],
                   [1, 0]], dtype=np.int64)
    states = np.array([[2, 0, 1, 3],
                       [1, 0, 2, 3]], dtype=np.int64)

    Nt = Gm.shape[1] 
    Nbaths = 2

    dh = (tau[-1] - tau[0]) / (tau.size - 1)

    G00c = np.zeros((Nt, Nbaths), dtype=Gm.dtype)
    F00c = np.zeros((Nt, Nbaths), dtype=Gm.dtype)

    Phi_tot = 0.0
  #// here we use the order : 0 < t1 < t2 < t3 < beta.   but start with t2, and t3 from t2 to Nt, t1 from 0 to t2
    for it2 in range(Nt):# all t2
        for id in range(2): # all diagrams?
            s0 = Ds[id, 0]# spin of first hyb
            s1 = Ds[id, 1]# spin of second hyb
            tg00_0 = 0.0
            tg00_1 = 0.0
            for it3 in range(it2, Nt):# all t3
                dy = dh
                if it3 == it2 or it3 == Nt - 1:
                    dy = 0.5 * dh
                if it3 == Nt - 1 and it2 == Nt - 1:
                    continue
                wg00_0 = 0.0
                wg00_1 = 0.0
                for it1 in range(it2 + 1):
                    dx = dh
                    if it1 == 0 or it1 == it2:
                        dx = 0.5 * dh
                    if it1 == 0 and it2 == 0:
                        continue
                    it1_it3 = Nt - 1 - (it3 - it1)#(t1-t3)+beta
                    wg00_0 += dx * Gm[states[id, 2], it1] * Gm[states[id, 3], it2 - it1] * Delta[s1, it1_it3]#delta[(t1-t3)+beta]
                    wg00_1 += dx * Gm[states[id, 3], it1] * Gm[states[id, 0], it2 - it1] * Delta[s0, it3 - it1]#delta[(t3-t1)]
                m_t3 = Nt - 1 - it3
                tg00_0 += dy * wg00_0 * Gm[states[id, 0], it3 - it2] * Gm[states[id, 1], m_t3]
                tg00_1 += dy * wg00_1 * Gm[states[id, 1], it3 - it2] * Gm[states[id, 2], m_t3]
            G00c[it2, s0] += tg00_0
            G00c[it2, s1] += tg00_1
            F00c[it2, s0] += tg00_0 * Nds[1 - s0, states[id, 1]]
            F00c[it2, s1] += tg00_1 * Nds[1 - s1, states[id, 2]]
            dz = 0.5 * dh if (it2 == 0 or it2 == Nt - 1) else dh
            Phi_tot += tg00_0 * 0.5 * Delta[s0, Nt - 1 - it2] * dz#delta[beta-t2]
            Phi_tot += tg00_1 * 0.5 * Delta[s1, Nt - 1 - it2] * dz#delta[beta-t2]
            # here actually Phi can be calculated from either tg00_0 or tg00_1, but we use both and take the average, hence the factor of 0.5

    G00 = G00c.T.copy()
    F00 = F00c.T.copy()
    Q=np.sum(Gm[:,-1])
    return Phi_tot, G00/Q,F00/Q

@numba.njit
def P_OCAP_new(tau, Gm, Delta,Nds):#, Nds
    '''
    This new one is more understandable, but less accurate numerically.
    '''
    Ds = np.array([[0, 1],
                   [1, 0]], dtype=np.int64)
    states = np.array([[2, 0, 1, 3],
                       [1, 0, 2, 3]], dtype=np.int64)

    Nt = Gm.shape[1] 
    Nbaths = 2

    dh = (tau[-1] - tau[0]) / (tau.size - 1)

    G00c = np.zeros((Nt, Nbaths), dtype=Gm.dtype)
    F00c = np.zeros((Nt, Nbaths), dtype=Gm.dtype)

    Phi_tot = 0.0
 #// here we use the order : 0 < t1 < t2 < t3 < beta
    for it3 in range(Nt):# all t3
        for id in range(2): # all diagrams?
            s0 = Ds[id, 0]# spin of first hyb of this diagram
            s1 = Ds[id, 1]# spin of second hyb
            tg00_0 = 0.0
            tg00_1 = 0.0
            for it2 in range(it3+1):# all t3
                dy = dh
                if it3 == it2 or it2 == 0:
                    dy = 0.5 * dh
                if it3 == 0 and it2 == 0:
                    continue
                wg00_0 = 0.0
                wg00_1 = 0.0
                for it1 in range(it2 + 1):
                    dx = dh
                    if it1 == 0 or it1 == it2:
                        dx = 0.5 * dh
                    if it1 == 0 and it2 == 0:
                        continue
                    it1_it3 = Nt - 1 - (it3 - it1)#(t1-t3)+beta
                    wg00_0 += dx * Gm[states[id, 2], it1] * Gm[states[id, 3], it2 - it1] * Delta[s1, it1_it3]#delta[(t1-t3)+beta]
                    wg00_1 += dx * Gm[states[id, 3], it1] * Gm[states[id, 0], it2 - it1] * Delta[s0, it3 - it1]#delta[(t3-t1)]
                m_t3 = Nt - 1 - it3
                tg00_0 = dy * wg00_0 * Gm[states[id, 0], it3 - it2] * Gm[states[id, 1], m_t3]
                tg00_1 = dy * wg00_1 * Gm[states[id, 1], it3 - it2] * Gm[states[id, 2], m_t3]

                G00c[it2, s0] += tg00_0
                G00c[it2, s1] += tg00_1
                F00c[it2, s0] += tg00_0 * Nds[1 - s0, states[id, 1]]
                F00c[it2, s1] += tg00_1 * Nds[1 - s1, states[id, 2]]
                dz = 0.5 * dh if (it2 == 0 or it2 == Nt - 1) else dh
                Phi_tot += tg00_0 * 0.5 * Delta[s0, Nt - 1 - it2] * dz#delta[beta-t2]
                Phi_tot += tg00_1 * 0.5 * Delta[s1, Nt - 1 - it2] * dz#delta[beta-t2]
            # here actually Phi can be calculated from either tg00_0 or tg00_1, but we use both and take the average, hence the factor of 0.5

    G00 = G00c.T.copy()
    F00 = F00c.T.copy()
    Q=np.sum(Gm[:,-1])
    return Phi_tot, G00/Q,F00/Q


def test():
    beta=25
    taulist=np.linspace(0,beta,512)
    Gm_read=np.loadtxt('answer_from_kristjan/PPG.0',unpack=True)[1:]
    delta_read=np.loadtxt('answer_from_kristjan/Deltat.inp',unpack=True)[1:]
    # print(Gm_read.shape,delta_read.shape)
    Gm=np.zeros((4,512))#0,up,dn,2
    delta=np.zeros((2,512))#up,dn
    Gm[0,:]=Gm_read[0]#0
    Gm[1,:]=Gm_read[1]#up
    Gm[2,:]=Gm_read[1]#dn, input date is spinless. up=dn
    Gm[3,:]=Gm_read[2]#double
    delta[0,:]=delta_read[0]#up=dn
    delta[1,:]=delta_read[0]

    Nds=np.array([[0,1,0,1],[0,0,1,1]])

    Sm_NCA,G_NCA,Phi_NCA=NCA(Gm,delta,beta,ifplot=True)# my NCA
    Sm_NCA_ref, G_NCA_ref,Phi_NCA_ref,F_NCA_ref=W_NCA(Gm,delta,beta,Nds)# translated from C++, OCA.h
    Sm_OCA=W_OCAP(taulist,Gm,delta)
    Phi_OCA,G_OCA,F_OCA=P_OCAP(taulist,Gm,delta,Nds)#,Nds

    order=1
    filename1='answer_from_kristjan/g00.{}'.format(order)
    filename2='answer_from_kristjan/Stval.{}'.format(order)
    G_read=np.loadtxt(filename1,unpack=True)[1:]
    Sm_read=np.loadtxt(filename2,unpack=True)[1:]

    # # plot
    # plt.plot(Sm_NCA[0],label='Sm[0]')
    # plt.plot(Sm_NCA[1],label='Sm[1]')
    # plt.plot(Sm_NCA[2],label='Sm[2]')
    # plt.plot(Sm_NCA[3],label='Sm[3]')
    # # plt.plot(Sm_NCA_ref[0],label='Sm_ref[0]')
    # # plt.plot(Sm_NCA_ref[1],label='Sm_ref[1]')
    # # plt.plot(Sm_NCA_ref[2],label='Sm_ref[2]')
    # # plt.plot(Sm_NCA_ref[3],label='Sm_ref[3]')
    # plt.plot(Sm_read[0],label='Sm_read[0]')
    # plt.plot(Sm_read[1],label='Sm_read[1]')
    # plt.plot(Sm_read[2],label='Sm_read[2]')
    # plt.legend()
    # plt.show()

    print(Phi_NCA_ref,Phi_NCA,Phi_OCA)

    plt.plot(G_NCA[0],label='G_NCA[0]')
    plt.plot(G_NCA[1],label='G_NCA[1]')
    plt.plot(G_read[0],label='G_read')
    plt.legend()
    plt.show()

    plt.plot(F_NCA_ref[0],label='F_NCA_ref[0]')
    plt.plot(F_NCA_ref[1],label='F_NCA_ref[1]')
    plt.plot(G_read[1],label='F_read')
    plt.legend()
    plt.show()




    order=2
    filename1='answer_from_kristjan/g00.{}'.format(order)
    filename2='answer_from_kristjan/Stval.{}'.format(order)
    G_read=np.loadtxt(filename1,unpack=True)[1:]
    Sm_read=np.loadtxt(filename2,unpack=True)[1:]

    plt.plot(G_OCA[0],label='G_OCA[0]')
    plt.plot(G_OCA[1],label='G_OCA[1]')
    plt.plot(G_read[0],label='G_read[0]')
    # plt.plot(G_read[1],label='G_read[1]')
    plt.legend()
    plt.show()

    plt.plot(F_OCA[0],label='F_OCA[0]')
    plt.plot(F_OCA[1],label='F_OCA[1]')
    plt.plot(G_read[1],label='F_read')
    plt.legend()
    plt.show()

    return 0

if __name__ == "__main__":
    test()