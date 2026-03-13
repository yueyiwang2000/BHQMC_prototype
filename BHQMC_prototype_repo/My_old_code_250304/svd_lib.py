import numpy as np
import matplotlib.pyplot as plt
import time
from scipy.sparse.linalg import svds
from scipy.optimize import root

'''
svd library. many of the functions are not used. 
I think only svd_prep,fermi_kernel,svd_kernel_fast are used.

One thing to pay attention:
in svd_kernel_fast, the svds function from scipy is not done in a deterministic way.
In parallel runs, the svd basis should be calulatated in the main process and broadcasted to all the processes.
'''



def fermi_kernel(t, w, beta):
    t = np.asarray(t)
    w = np.asarray(w)

    x = beta * w / 2.0
    y = 2.0 * t / beta - 1.0

    result = np.zeros((t.size, w.size))

    mask_large_x = x > 100
    mask_small_x = x < -100
    mask_mid_x = ~mask_large_x & ~mask_small_x
    # print(mask_large_x,mask_mid_x,mask_small_x)
    result[:,mask_large_x] = np.exp(-x[None,mask_large_x] * (y[:,None] + 1.0))
    result[:,mask_small_x] = np.exp(x[None,mask_small_x] * (1.0 - y[:,None]))
    result[:,mask_mid_x] = np.exp(-x[None,mask_mid_x] * y[:,None]) / (2.0 * np.cosh(x[None,mask_mid_x]))

    return result

def PPG_kernel(t,w,beta):
    return np.exp(-t[:,None]*w[None,:])

def svd_kernel_fast(ker,lmax):
    '''
    if we are only looking for the first few sigular values, there is a faster way, especially when the size of the kernel is much greater than lmax.
    ker(x,y)=U@sigma@VT
    shape of output: u=(lmax,taunum) sigma=(lmax) v=(lmax,omnum)
    '''
    U, Sigma, VT = svds(ker, k=lmax)
    U = U[:, ::-1]
    Sigma = Sigma[::-1]
    VT = VT[::-1, :]
    return U.T,Sigma,VT

def ortho_check(u,lmax):
    '''
    check the orthogonality of different columns in u and v.
    '''
    for i in np.arange(lmax):
        for j in np.arange(lmax):
            res=np.sum(u[i,:]*u[j,:])# check u
            # res=np.sum(u[i]*u[j])# check v
            print(res)
    return 0

def inner_prod(Gtau,u):
    coeffs=np.sum(Gtau[:]*u,axis=(1)).real
    return coeffs

def restore_Gf(coeff,u):
    # inter=sym+1# sym=0 means count every coeff,1 means skip 0th, 2nd, 4th,....coeffs.because of the  symmetry.
    return np.sum(coeff[:,None]*u,axis=(0))

def restore(coeff,u):
    # inter=sym+1# sym=0 means count every coeff,1 means skip 0th, 2nd, 4th,....coeffs.because of the  symmetry.
    return np.dot(coeff,u)

def svd_fit(filename,ut,taulist,index):
    G_read=np.loadtxt(filename,unpack=True)[1:]
    coeff=inner_prod(G_read[index],ut)
    print(coeff)
    G_restored=restore_Gf(coeff,ut)
    # plot
    plt.plot(taulist,G_read[index],label='G_read')
    plt.plot(taulist,G_restored,label='G_restored')
    plt.legend()
    plt.show()
    return G_restored

def svd_check():
    beta=25
    taunum=512
    lm=10
    nfreq=500
    taulist=np.linspace(0,beta,taunum)#
    omlist=(2*np.arange(2*nfreq)+1-2*nfreq)*np.pi/beta 
    # omlist2=(2*np.arange(2*nfreq))*np.pi/beta 
    ker1=fermi_kernel(taulist,omlist,beta)
    # ker2=PPG_kernel(taulist,omlist2,beta)
    ut1,sig1,v1=svd_kernel_fast(ker1,lm)
    # for l in np.arange(lm):
    #     plt.plot(taulist,ut1[l],label='ut1 {}'.format(l))
    #     plt.legend()
    #     plt.show()
    print(np.shape(ut1))
    print(np.shape(v1))

    order=5
    filename_g00='answer_from_kristjan/g00.{}'.format(order)
    filename_Stval='answer_from_kristjan/Stval.{}'.format(order)
    filename_Deltat='answer_from_kristjan/Deltat.inp'
    filename_PPG='answer_from_kristjan/PPG.0'
    svd_fit(filename_Stval,ut1,taulist,0)
    svd_fit(filename_Stval,ut1,taulist,1)
    return 0

def give_tan_mesh(x0, L, Nw):
    """生成正切型频率网格 (Python版本)"""
    tnw = np.tan(np.pi/(2*Nw))
    
    # 约束x0的有效范围
    x0_max = L * 0.25 * Nw * tnw**2
    if x0 > x0_max:
        x0 = x0_max - 1e-15
    
    # 初始猜测
    d0 = Nw/2 * (tnw - np.sqrt(tnw**2 - 4*x0/(L*Nw)))
    w0 = L * d0
    x_init = [d0, w0]
    
    # 定义方程组
    def equations(vars):
        d, w = vars
        eq1 = L - w / np.tan(d)
        eq2 = x0 - w * np.tan(np.pi/(2*Nw) - d/Nw)
        return [eq1, eq2]
    
    # 求解非线性方程组
    sol = root(equations, x_init, method='hybr')
    if not sol.success:
        raise RuntimeError("Failed to solve equations: " + sol.message)
    
    d, w = sol.x
    dh = 1.0/(2*Nw)
    
    # 生成网格
    t0 = np.linspace(0, 1, 2*Nw+1)
    t = t0 * (np.pi - 2*d) - np.pi/2 + d
    om = w * np.tan(t)
    dom = dh * w * (np.pi - 2*d) / (np.cos(t)**2)
    
    return om, dom, x0

def give_double_exp_mesh(beta, ntau_):
    """
    Create a non-uniform mesh on [0, beta] with points more densely clustered near endpoints.
    
    Parameters:
    -----------
    beta : float
        Upper bound of the range
    ntau_ : int
        Number of mesh points
    
    Returns:
    --------
    tau : numpy.ndarray
        Mesh points on [0, beta]
    tau_dh : numpy.ndarray
        Weights/spacings for the mesh points
    """
    al = 2.1
    tau = np.zeros(ntau_)
    tau_dh = np.zeros(ntau_)
    
    ntau = ntau_ - 2
    dh = beta / (ntau - 1.0)
    
    # Create the internal points
    for i in range(ntau):
        t = 2 * i / (ntau - 1.0) - 1.0
        x0 = np.pi / 2.0 * np.sinh(al * t)
        tau[i+1] = (np.tanh(x0) + 1.0) * (beta / 2.0)
        tau_dh[i+1] = dh * al * np.pi / 2.0 * np.cosh(al * t) / (np.cosh(x0)**2)
    
    # Set boundary points
    tau[0] = 0.0
    tau[ntau_-1] = beta
    tau_dh[0] = tau[1] - tau[0]
    tau_dh[ntau_-1] = beta - tau[ntau_-2]
    
    return tau, tau_dh


def svd_prep(taunum,beta,lmax):
    '''
    svd basis using equispaced frequency mesh.
    '''
    nfreq=500
    omlist=(2*np.arange(2*nfreq)+1-2*nfreq)*np.pi/beta 
    # L=10
    # Nw=500
    # x0=0.01
    # omlist,dom,x0=give_tan_mesh(x0,L,Nw)
    # taulist=np.linspace(0,beta,taunum)#
    taulist=(np.arange(taunum)+0.5)/taunum*beta
    ker=fermi_kernel(taulist,omlist,beta)
    ut1,sig1,v1=svd_kernel_fast(ker,lmax)
    # print(sig1)
    # order=1
    # filename_Stval='answer_from_kristjan/Stval.{}'.format(order)
    # svd_fit(filename_Stval,ut1,taulist,0)
    return ut1

def svd_prep2(taunum,beta,lmax):
    '''
    svd basis using double_exp_mesh.
    '''
    nfreq=500
    omlist=(2*np.arange(2*nfreq)+1-2*nfreq)*np.pi/beta 
    taulist=give_double_exp_mesh(beta,taunum)[0]
    ker=fermi_kernel(taulist,omlist,beta)
    ut1,sig1,v1=svd_kernel_fast(ker,lmax)
    # order=1
    # filename_Stval='answer_from_kristjan/Stval.{}'.format(order)
    # svd_fit(filename_Stval,ut1,taulist,0)
    return ut1,taulist

if __name__ == "__main__":
    svd_check()