import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'

import time
import math
import glob
import pickle
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

matplotlib.rcParams['savefig.dpi']     = 300
matplotlib.rcParams['figure.dpi']      = 300
matplotlib.rcParams['savefig.format']  = 'pdf'
matplotlib.rcParams['pdf.fonttype']    = 42
matplotlib.rcParams['pdf.compression'] = 6


import torch
import torch.nn as nn
from torch.autograd import grad
from torch.optim import Adam
from torch.optim.lr_scheduler import MultiStepLR
import torch.multiprocessing as mp
import csv

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

BASE_OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                               "poisson3d_ablation_results")
LR = 1e-3
MM = 10
EMA_ALPHA = 0.5
ADAM_EPOCHS = 30000
I_PRINT = 100

SEEDS = [0, 42, 1234, 2026]
ROUNDS_PER_SEED = 10
LAYER_SIZES = [3, 50, 50, 50, 50, 1]   
N_R = 20000
N_BC = 100          
DELTA_N = 100       
N_EVAL = 100000     


LX = LY = LZ = 0.0
RX = RY = RZ = 1.0

LR_GAMMA = 0.1
MILESTONES = [10000, 20000]

PREDICT_BATCH = 50000   
GRAD_EPS = 1e-12


class Sine(nn.Module):
    def __init__(self, w0=1.0):
        super().__init__()
        self.w0 = w0
    def forward(self, x):
        return torch.sin(self.w0 * x)

class Layer(nn.Module):
    def __init__(self, in_features, out_features, activation):
        super(Layer, self).__init__()
        self.linear = nn.Linear(in_features=in_features, out_features=out_features)
        gain = 5.0 / 3.0 if isinstance(activation, nn.Tanh) else 1.0
        nn.init.xavier_normal_(self.linear.weight, gain=gain)
        nn.init.zeros_(self.linear.bias)
    def forward(self, x):
        return self.linear(x)

class PINN(nn.Module):
    def __init__(self, sizes, mean=None, std=None, activation=nn.Tanh()):
        super(PINN, self).__init__()
        self.mean = mean
        self.std = std
        if activation == 'sin':
            activation = Sine()
        elif activation == 'relu':
            activation = nn.ReLU()
        layers = []
        for i in range(len(sizes) - 2):
            linear = Layer(sizes[i], sizes[i + 1], activation)
            layers += [linear, activation]
        layers += [Layer(sizes[-2], sizes[-1], activation)]
        self.net = nn.Sequential(*layers)
    def forward(self, x):
        X = x if self.mean is None else (x - self.mean) / self.std
        return self.net(X)

class Net_attention(nn.Module):
    def __init__(self, layers, mean=None, std=None):
        super(Net_attention, self).__init__()
        self.layers = layers
        self.mean = mean
        self.std = std
        self.activation = nn.Tanh()
        self.linear = nn.ModuleList([
            nn.Linear(layers[i], layers[i + 1]) for i in range(len(layers) - 1)
        ])
        self.attention1 = nn.Linear(layers[0], layers[1])
        self.attention2 = nn.Linear(layers[0], layers[1])
        for i in range(len(layers) - 1):
            nn.init.xavier_normal_(self.linear[i].weight.data, gain=1.0)
            nn.init.zeros_(self.linear[i].bias.data)
        nn.init.xavier_normal_(self.attention1.weight.data, gain=1.0)
        nn.init.zeros_(self.attention1.bias.data)
        nn.init.xavier_normal_(self.attention2.weight.data, gain=1.0)
        nn.init.zeros_(self.attention2.bias.data)
        self.encoder1_out = None
        self.encoder2_out = None
    def forward(self, x):
        if not torch.is_tensor(x):
            x = torch.from_numpy(x)
        X = x if self.mean is None else (x - self.mean) / self.std
        a = self.activation(self.linear[0](X))
        encoder_1 = self.activation(self.attention1(X))
        encoder_2 = self.activation(self.attention2(X))
        self.encoder1_out = encoder_1.detach()
        self.encoder2_out = encoder_2.detach()
        a = a * encoder_1 + (1 - a) * encoder_2
        for i in range(1, len(self.layers) - 2):
            z = self.linear[i](a)
            a = self.activation(z)
            a = a * encoder_1 + (1 - a) * encoder_2
        a = self.linear[-1](a)
        return a


def predict_batched(net, X_eval, batch=PREDICT_BATCH):

    outs = []
    with torch.no_grad():
        for i in range(0, len(X_eval), batch):
            xb = torch.tensor(X_eval[i:i + batch], dtype=torch.float32, device=device)
            out = net(xb)                                          
            outs.append(out.detach().cpu().numpy().reshape(-1))    
    result = np.concatenate(outs, axis=0)                         
    assert result.shape[0] == len(X_eval), \
        f"predict_batched length error: got {result.shape[0]}, expected {len(X_eval)}"
    return result

def loss_grad_stats(loss, net):
    grad_ = torch.zeros((0), dtype=torch.float64, device=device)
    for m in net.modules():
        if not isinstance(m, nn.Linear):
            continue
        w = grad(loss, m.weight, retain_graph=True, allow_unused=True)[0]
        b = grad(loss, m.bias, retain_graph=True, allow_unused=True)[0]
        if w is not None and b is not None:
            grad_ = torch.cat((grad_, w.view(-1), b))
        elif w is not None:
            grad_ = torch.cat((grad_, w.view(-1)))
        elif b is not None:
            grad_ = torch.cat((grad_, b))
    mean = torch.mean(grad_)
    diffs = grad_ - mean
    std = torch.std(grad_)
    zscores = diffs / (std + 1e-30)
    kurtoses = torch.mean(torch.pow(zscores, 4.0))
    return std, kurtoses

def loss_grad_max_mean(loss, net, lambg=1.0):
    grad_ = torch.zeros((0), dtype=torch.float64, device=device)
    for m in net.modules():
        if not isinstance(m, nn.Linear):
            continue
        w = torch.abs(lambg * grad(loss, m.weight, retain_graph=True, allow_unused=True)[0])
        b_grad = grad(loss, m.bias, retain_graph=True, allow_unused=True)[0]
        b = torch.abs(lambg * b_grad) if b_grad is not None else None
        if b is not None:
            grad_ = torch.cat((grad_, w.view(-1), b))
        else:
            grad_ = torch.cat((grad_, w.view(-1)))
    return torch.max(grad_), torch.mean(grad_)

def compute_gradient_statistics(l_reg, l_bc_x, l_bc_y, l_bc_z, net,
                                lambd_bc_x, lambd_bc_y, lambd_bc_z):
    stdr, kurtr = loss_grad_stats(l_reg, net)
    stdbx, kurtbx = loss_grad_stats(l_bc_x, net)
    stdby, kurtby = loss_grad_stats(l_bc_y, net)
    stdbz, kurtbz = loss_grad_stats(l_bc_z, net)
    maxr, meanr = loss_grad_max_mean(l_reg, net)
    maxbx, meanbx = loss_grad_max_mean(l_bc_x, net, lambg=lambd_bc_x)
    maxby, meanby = loss_grad_max_mean(l_bc_y, net, lambg=lambd_bc_y)
    maxbz, meanbz = loss_grad_max_mean(l_bc_z, net, lambg=lambd_bc_z)
    return {
        'stdr': stdr, 'stdbx': stdbx, 'stdby': stdby, 'stdbz': stdbz,
        'kurtr': kurtr, 'kurtbx': kurtbx, 'kurtby': kurtby, 'kurtbz': kurtbz,
        'maxr': maxr, 'maxbx': maxbx, 'maxby': maxby, 'maxbz': maxbz,
        'meanr': meanr, 'meanbx': meanbx, 'meanby': meanby, 'meanbz': meanbz,
    }


def _u_exact(pts):
    return (np.sin(np.pi * pts[:, 0:1]) *
            np.sin(np.pi * pts[:, 1:2]) *
            np.sin(np.pi * pts[:, 2:3]))

def sampler(num_r, num_b):
    X_train_np = np.random.rand(num_r, 3).astype(np.float32)
    X_train = torch.tensor(X_train_np, dtype=torch.float32,
                           requires_grad=True, device=device)

    yz = np.random.rand(num_b, 2).astype(np.float32)
    X_x0 = np.hstack([np.zeros((num_b, 1), dtype=np.float32), yz])

    yz = np.random.rand(num_b, 2).astype(np.float32)
    X_x1 = np.hstack([np.ones((num_b, 1), dtype=np.float32), yz])

    xz = np.random.rand(num_b, 2).astype(np.float32)
    X_y0 = np.hstack([xz[:, 0:1], np.zeros((num_b, 1), dtype=np.float32), xz[:, 1:2]])

    xz = np.random.rand(num_b, 2).astype(np.float32)
    X_y1 = np.hstack([xz[:, 0:1], np.ones((num_b, 1), dtype=np.float32), xz[:, 1:2]])

    xy = np.random.rand(num_b, 2).astype(np.float32)
    X_z0 = np.hstack([xy, np.zeros((num_b, 1), dtype=np.float32)])

    xy = np.random.rand(num_b, 2).astype(np.float32)
    X_z1 = np.hstack([xy, np.ones((num_b, 1), dtype=np.float32)])

    X_bc_x_np = np.vstack([X_x0, X_x1])
    X_bc_y_np = np.vstack([X_y0, X_y1])
    X_bc_z_np = np.vstack([X_z0, X_z1])

    X_bc_x = torch.tensor(X_bc_x_np, dtype=torch.float32, device=device)
    X_bc_y = torch.tensor(X_bc_y_np, dtype=torch.float32, device=device)
    X_bc_z = torch.tensor(X_bc_z_np, dtype=torch.float32, device=device)

    U_bc_x = torch.zeros(X_bc_x.shape[0], 1, dtype=torch.float32, device=device)
    U_bc_y = torch.zeros(X_bc_y.shape[0], 1, dtype=torch.float32, device=device)
    U_bc_z = torch.zeros(X_bc_z.shape[0], 1, dtype=torch.float32, device=device)

    all_pts = np.vstack([X_train_np,
                         X_bc_x_np, X_bc_y_np, X_bc_z_np])
    X_mean = torch.tensor(np.mean(all_pts, axis=0, keepdims=True),
                          dtype=torch.float32, device=device)
    X_std = torch.tensor(np.std(all_pts, axis=0, keepdims=True),
                         dtype=torch.float32, device=device)

    n_grid = DELTA_N
    xg = np.linspace(LX, RX, n_grid)
    yg = np.linspace(LY, RY, n_grid)
    zg = np.linspace(LZ, RZ, n_grid)

    X_eval = np.random.rand(N_EVAL, 3).astype(np.float32)
    u_sol = _u_exact(X_eval)

    return (X_train, X_bc_x, X_bc_y, X_bc_z,
            U_bc_x, U_bc_y, U_bc_z,
            X_mean, X_std,
            xg, yg, zg, X_eval, u_sol)

def poisson_res(uhat, data):
    x = data[:, 0:1]
    y = data[:, 1:2]
    z = data[:, 2:3]
    du = grad(outputs=uhat, inputs=data,
              grad_outputs=torch.ones_like(uhat), create_graph=True)[0]
    dudxx = grad(outputs=du[:, 0:1], inputs=data,
                 grad_outputs=torch.ones_like(uhat), create_graph=True)[0][:, 0:1]
    dudyy = grad(outputs=du[:, 1:2], inputs=data,
                 grad_outputs=torch.ones_like(uhat), create_graph=True)[0][:, 1:2]
    dudzz = grad(outputs=du[:, 2:3], inputs=data,
                 grad_outputs=torch.ones_like(uhat), create_graph=True)[0][:, 2:3]
    s = torch.sin(np.pi * x) * torch.sin(np.pi * y) * torch.sin(np.pi * z)
    source = -3.0 * (np.pi ** 2) * s
    return dudxx + dudyy + dudzz - source

def update_weights_welford(stats, L_t, N_l, lam_avg_x, lam_avg_y, lam_avg_z,
                            running_mean_L, variant='mean'):
    if variant == 'mean':
        hat_all = (stats['maxr'] / (stats['meanbx'] + 1e-30) +
                   stats['maxr'] / (stats['meanby'] + 1e-30) +
                   stats['maxr'] / (stats['meanbz'] + 1e-30))
    elif variant == 'std':
        hat_all = (stats['stdr'] / (stats['stdbx'] + 1e-30) +
                   stats['stdr'] / (stats['stdby'] + 1e-30) +
                   stats['stdr'] / (stats['stdbz'] + 1e-30))
    elif variant == 'kurt':
        covr = stats['stdr'] / (stats['kurtr'] + 1e-30)
        covbx = stats['stdbx'] / (stats['kurtbx'] + 1e-30)
        covby = stats['stdby'] / (stats['kurtby'] + 1e-30)
        covbz = stats['stdbz'] / (stats['kurtbz'] + 1e-30)
        hat_all = covr / (covbx + 1e-30) + covr / (covby + 1e-30) + covr / (covbz + 1e-30)
    else:
        raise ValueError(f"Unknown variant: {variant}")
    mean_param = 1.0 - 1.0 / N_l
    running_mean_L = mean_param * running_mean_L + (1 - mean_param) * L_t.detach()
    l_t_vector = L_t / (running_mean_L + 1e-30)
    sum_non_res = l_t_vector[1] + l_t_vector[2] + l_t_vector[3] + 1e-30
    hat_x = hat_all * l_t_vector[1] / sum_non_res
    hat_y = hat_all * l_t_vector[2] / sum_non_res
    hat_z = hat_all * l_t_vector[3] / sum_non_res
    lambd_x = lam_avg_x + (1.0 / N_l) * (hat_x - lam_avg_x)
    lambd_y = lam_avg_y + (1.0 / N_l) * (hat_y - lam_avg_y)
    lambd_z = lam_avg_z + (1.0 / N_l) * (hat_z - lam_avg_z)
    return lambd_x, lambd_y, lambd_z, lambd_x, lambd_y, lambd_z, running_mean_L

def update_weights_ema(stats, L_t, lambd_x, lambd_y, lambd_z,
                       running_mean_L, alpha=EMA_ALPHA, variant='mean'):
    if variant == 'mean':
        hat_all = (stats['maxr'] / (stats['meanbx'] + 1e-30) +
                   stats['maxr'] / (stats['meanby'] + 1e-30) +
                   stats['maxr'] / (stats['meanbz'] + 1e-30))
    elif variant == 'std':
        hat_all = (stats['stdr'] / (stats['stdbx'] + 1e-30) +
                   stats['stdr'] / (stats['stdby'] + 1e-30) +
                   stats['stdr'] / (stats['stdbz'] + 1e-30))
    elif variant == 'kurt':
        covr = stats['stdr'] / (stats['kurtr'] + 1e-30)
        covbx = stats['stdbx'] / (stats['kurtbx'] + 1e-30)
        covby = stats['stdby'] / (stats['kurtby'] + 1e-30)
        covbz = stats['stdbz'] / (stats['kurtbz'] + 1e-30)
        hat_all = covr / (covbx + 1e-30) + covr / (covby + 1e-30) + covr / (covbz + 1e-30)
    else:
        raise ValueError(f"Unknown variant: {variant}")
    running_mean_L = (1 - alpha) * running_mean_L + alpha * L_t.detach()
    l_t_vector = L_t / (running_mean_L + 1e-30)
    sum_non_res = l_t_vector[1] + l_t_vector[2] + l_t_vector[3] + 1e-30
    hat_x = hat_all * l_t_vector[1] / sum_non_res
    hat_y = hat_all * l_t_vector[2] / sum_non_res
    hat_z = hat_all * l_t_vector[3] / sum_non_res
    lambd_x = (1 - alpha) * lambd_x + alpha * hat_x
    lambd_y = (1 - alpha) * lambd_y + alpha * hat_y
    lambd_z = (1 - alpha) * lambd_z + alpha * hat_z
    return lambd_x, lambd_y, lambd_z, running_mean_L

METHODS = {
    'PINN': {'network': 'pinn', 'weight_strategy': 'equal', 'variant': 'mean',
             'description': 'Vanilla PINN (equal weighting, no attention)'},
    'PINN_Att': {'network': 'attention', 'weight_strategy': 'equal', 'variant': 'mean',
                 'description': 'PINN + attention only (equal weighting)'},
    'DBPINN_Att_EMA_mean': {'network': 'attention', 'weight_strategy': 'ema', 'variant': 'mean',
                            'description': 'DB-PINN + attention, EMA (max/mean ratio)'},
    'DBPINN_Att_EMA_std': {'network': 'attention', 'weight_strategy': 'ema', 'variant': 'std',
                           'description': 'DB-PINN + attention, EMA (std ratio)'},
    'DBPINN_Att_EMA_kurt': {'network': 'attention', 'weight_strategy': 'ema', 'variant': 'kurt',
                            'description': 'DB-PINN + attention, EMA (kurtosis ratio)'},
    'DB_PINN_mean': {'network': 'pinn', 'weight_strategy': 'welford', 'variant': 'mean',
                     'description': 'DB-PINN (Welford, max/mean ratio, no attention)'},
    'DB_PINN_std': {'network': 'pinn', 'weight_strategy': 'welford', 'variant': 'std',
                    'description': 'DB-PINN (Welford, std ratio, no attention)'},
    'DB_PINN_kurt': {'network': 'pinn', 'weight_strategy': 'welford', 'variant': 'kurt',
                     'description': 'DB-PINN (Welford, kurtosis ratio, no attention)'},
    'DBA_PINN_mean': {'network': 'attention', 'weight_strategy': 'welford', 'variant': 'mean',
                      'description': 'DBA-PINN (Welford, max/mean ratio + attention)'},
    'DBA_PINN_std': {'network': 'attention', 'weight_strategy': 'welford', 'variant': 'std',
                     'description': 'DBA-PINN (Welford, std ratio + attention)'},
    'DBA_PINN_kurt': {'network': 'attention', 'weight_strategy': 'welford', 'variant': 'kurt',
                      'description': 'DBA-PINN (Welford, kurtosis ratio + attention)'},
    'SA_PINN': {'network': 'pinn', 'weight_strategy': 'sa', 'variant': 'mean',
                'description': 'SA-PINN (self-adaptive scalar weight, gradient ascent)'},
}

COLORS = {
    'PINN': 'gray', 'PINN_Att': 'blue',
    'DBPINN_Att_EMA_mean': 'orange', 'DBPINN_Att_EMA_std': 'teal',
    'DBPINN_Att_EMA_kurt': 'darkred',
    'DB_PINN_mean': 'purple', 'DB_PINN_std': 'cyan', 'DB_PINN_kurt': 'brown',
    'DBA_PINN_mean': 'magenta', 'DBA_PINN_std': 'lime', 'DBA_PINN_kurt': 'navy',
    'SA_PINN': 'olive',
}

BC_COLORS = {'x': '#d62728', 'y': '#1f77b4', 'z': '#2ca02c'}

def train_method(method_name, run_id=0, save_dir=None, seed=None):
    cfg = METHODS[method_name]
    print(f"\n{'='*70}")
    print(f"Training: {method_name}  (run {run_id}, seed={seed})")
    print(f"  Network: {cfg['network']}")
    print(f"  Weight strategy: {cfg['weight_strategy']}")
    print(f"  Description: {cfg['description']}")
    print(f"{'='*70}\n", flush=True)

    if seed is None:
        seed = 1234 + run_id
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    (X_train, X_bc_x, X_bc_y, X_bc_z,
     U_bc_x, U_bc_y, U_bc_z,
     X_mean, X_std,
     xg, yg, zg, X_eval, u_sol) = sampler(N_R, N_BC)

    if cfg['network'] == 'pinn':
        net = PINN(sizes=LAYER_SIZES, mean=X_mean, std=X_std,
                   activation=nn.Tanh()).to(device)
    else:
        net = Net_attention(LAYER_SIZES, mean=X_mean, std=X_std).to(device)

    n_params = sum(p.numel() for p in net.parameters() if p.requires_grad)

    lambd_bc_x = torch.ones(1, device=device)
    lambd_bc_y = torch.ones(1, device=device)
    lambd_bc_z = torch.ones(1, device=device)
    lambda_sa = None
    lambda_optimizer = None
    if cfg['weight_strategy'] == 'sa':
        lambda_sa = torch.tensor(1.0, requires_grad=True, device=device)
        lambda_optimizer = Adam([lambda_sa], lr=0.01)

    N_l = 0
    lam_avg_x = torch.zeros(1, device=device)
    lam_avg_y = torch.zeros(1, device=device)
    lam_avg_z = torch.zeros(1, device=device)
    running_mean_L = torch.zeros(1, device=device)

    history = {
        'loss': [], 'loss_r': [], 'loss_bc_x': [], 'loss_bc_y': [], 'loss_bc_z': [],
        'l2_error': [], 'lambd_bc_x': [], 'lambd_bc_y': [], 'lambd_bc_z': [],
        'u_mean': [], 'u_std': [], 'v_mean': [], 'v_std': [], 'uv_cosim': [],
        'grad_stdr': [], 'grad_stdbx': [], 'grad_stdby': [], 'grad_stdbz': [],
        'grad_kurtr': [], 'grad_kurtbx': [], 'grad_kurtby': [], 'grad_kurtbz': [],
        'grad_maxr': [], 'grad_maxbx': [], 'grad_maxby': [], 'grad_maxbz': [],
        'grad_meanr': [], 'grad_meanbx': [], 'grad_meanby': [], 'grad_meanbz': [],
    }
    uv_snapshots = {}

    optimizer = Adam(net.parameters(), lr=LR)
    scheduler = MultiStepLR(optimizer, milestones=MILESTONES, gamma=LR_GAMMA)

    print("--- Adam Phase ---", flush=True)
    start_time = time.time()
    for epoch in range(ADAM_EPOCHS):
        uhat = net(X_train)
        res = poisson_res(uhat, X_train)
        l_reg = torch.mean(res ** 2)

        l_bc_x = (torch.mean((net(X_bc_x) - U_bc_x) ** 2))
        l_bc_y = (torch.mean((net(X_bc_y) - U_bc_y) ** 2))
        l_bc_z = (torch.mean((net(X_bc_z) - U_bc_z) ** 2))
        L_t = torch.stack((l_reg, l_bc_x, l_bc_y, l_bc_z))

        stats_for_log = None
        with torch.no_grad():
            if epoch % MM == 0:
                if cfg['weight_strategy'] == 'equal':
                    lambd_bc_x = torch.ones(1, device=device)
                    lambd_bc_y = torch.ones(1, device=device)
                    lambd_bc_z = torch.ones(1, device=device)
                else:
                    N_l += 1
                    stats = compute_gradient_statistics(
                        l_reg, l_bc_x, l_bc_y, l_bc_z, net,
                        lambd_bc_x, lambd_bc_y, lambd_bc_z)
                    stats_for_log = stats
                    if epoch == 0:
                        lam_avg_x = torch.zeros(1, device=device)
                        lam_avg_y = torch.zeros(1, device=device)
                        lam_avg_z = torch.zeros(1, device=device)
                        running_mean_L = torch.zeros(1, device=device)
                    if cfg['weight_strategy'] == 'welford':
                        (lambd_bc_x, lambd_bc_y, lambd_bc_z,
                         lam_avg_x, lam_avg_y, lam_avg_z,
                         running_mean_L) = update_weights_welford(
                            stats, L_t, N_l, lam_avg_x, lam_avg_y, lam_avg_z,
                            running_mean_L, variant=cfg.get('variant', 'mean'))
                    elif cfg['weight_strategy'] == 'ema':
                        (lambd_bc_x, lambd_bc_y, lambd_bc_z,
                         running_mean_L) = update_weights_ema(
                            stats, L_t, lambd_bc_x, lambd_bc_y, lambd_bc_z,
                            running_mean_L, alpha=EMA_ALPHA,
                            variant=cfg.get('variant', 'mean'))

        if cfg['weight_strategy'] == 'sa':
            loss = l_reg + lambda_sa * (l_bc_x + l_bc_y + l_bc_z)
        else:
            loss = (l_reg +
                    lambd_bc_x.item() * l_bc_x +
                    lambd_bc_y.item() * l_bc_y +
                    lambd_bc_z.item() * l_bc_z)

        if epoch % I_PRINT == 0:
            if stats_for_log is None:
                stats_for_log = compute_gradient_statistics(
                    l_reg, l_bc_x, l_bc_y, l_bc_z, net,
                    lambd_bc_x, lambd_bc_y, lambd_bc_z)
            for gk in ('stdr', 'stdbx', 'stdby', 'stdbz',
                       'kurtr', 'kurtbx', 'kurtby', 'kurtbz',
                       'maxr', 'maxbx', 'maxby', 'maxbz',
                       'meanr', 'meanbx', 'meanby', 'meanbz'):
                history[f'grad_{gk}'].append(float(stats_for_log[gk].detach()))

            out_flat = predict_batched(net, X_eval)          
            if epoch == 0:
                print(f"  [DBG] method={method_name}, "
                      f"X_eval.shape={X_eval.shape}, "
                      f"out_flat.shape={out_flat.shape}", flush=True)
            out = out_flat.reshape(u_sol.shape)              
            tmp = np.linalg.norm(out.reshape(-1) - u_sol.reshape(-1)) / \
                  np.linalg.norm(u_sol.reshape(-1))

            if cfg['network'] == 'attention' and net.encoder1_out is not None:
                U_np = net.encoder1_out.cpu().numpy()
                V_np = net.encoder2_out.cpu().numpy()
                history['u_mean'].append(float(U_np.mean()))
                history['u_std'].append(float(U_np.std()))
                history['v_mean'].append(float(V_np.mean()))
                history['v_std'].append(float(V_np.std()))
                Um = U_np - U_np.mean(axis=1, keepdims=True)
                Vm = V_np - V_np.mean(axis=1, keepdims=True)
                cos = np.mean(np.sum(Um * Vm, axis=1) /
                              (np.linalg.norm(Um, axis=1) *
                               np.linalg.norm(Vm, axis=1) + 1e-12))
                history['uv_cosim'].append(float(cos))
                if epoch in (0, 3000, 9000, 15000, 21000, 27000):
                    uv_snapshots[epoch] = (U_np.copy(), V_np.copy())
            else:
                history['u_mean'].append(np.nan)
                history['u_std'].append(np.nan)
                history['v_mean'].append(np.nan)
                history['v_std'].append(np.nan)
                history['uv_cosim'].append(np.nan)
            history['loss'].append(loss.item())
            history['loss_r'].append(l_reg.item())
            history['loss_bc_x'].append(l_bc_x.item())
            history['loss_bc_y'].append(l_bc_y.item())
            history['loss_bc_z'].append(l_bc_z.item())
            history['l2_error'].append(tmp)
            if cfg['weight_strategy'] == 'sa' and lambda_sa is not None:
                lv = lambda_sa.item()
                history['lambd_bc_x'].append(lv)
                history['lambd_bc_y'].append(lv)
                history['lambd_bc_z'].append(lv)
            else:
                history['lambd_bc_x'].append(lambd_bc_x.item())
                history['lambd_bc_y'].append(lambd_bc_y.item())
                history['lambd_bc_z'].append(lambd_bc_z.item())
            if epoch % (I_PRINT * 20) == 0:
                print(f"  Adam [{epoch+1:5d}/{ADAM_EPOCHS}] loss={loss.item():.4f} "
                      f"r={l_reg.item():.6f} bc_x={l_bc_x.item():.6f} "
                      f"bc_y={l_bc_y.item():.6f} bc_z={l_bc_z.item():.6f} "
                      f"L2={tmp*100:.3f}% "
                      f"lr={optimizer.param_groups[0]['lr']:.2e}", flush=True)

        optimizer.zero_grad()
        if lambda_optimizer is not None:
            lambda_optimizer.zero_grad()
        loss.backward()
        if cfg['weight_strategy'] == 'sa' and lambda_optimizer is not None:
            lambda_sa.grad = -lambda_sa.grad
            lambda_optimizer.step()
            with torch.no_grad():
                lambda_sa.clamp_(1e-6, 1e5)
        optimizer.step()
        scheduler.step()

    train_time = time.time() - start_time
    total_optimizer_steps = ADAM_EPOCHS
    grad_evals = ADAM_EPOCHS + N_l
    print(f"  Adam training time: {train_time:.1f}s | "
          f"trainable params: {n_params} | optimizer steps: {total_optimizer_steps}",
          flush=True)

    out = predict_batched(net, X_eval).reshape(u_sol.shape)
    final_l2 = np.linalg.norm(out.reshape(-1) - u_sol.reshape(-1)) / \
               np.linalg.norm(u_sol.reshape(-1))
    final_mae = np.mean(np.abs(out.reshape(-1) - u_sol.reshape(-1)))
    print(f"\n  Final Results ({method_name}):", flush=True)
    print(f"    Relative L2 error: {final_l2:.6e} ({final_l2*100:.4f}%)", flush=True)
    print(f"    MAE: {final_mae:.6e}", flush=True)
    print(f"    Training time: {train_time:.1f}s", flush=True)

    if save_dir:
        os.makedirs(save_dir, exist_ok=True)

        n_grid = DELTA_N
        xg_plot = np.linspace(LX, RX, n_grid)
        yg_plot = np.linspace(LY, RY, n_grid)
        zg_plot = np.linspace(LZ, RZ, n_grid)

        Y, Z = np.meshgrid(yg_plot, zg_plot, indexing='ij')
        X_fix = np.full_like(Y, 0.5)
        pts_x = np.stack([X_fix.ravel(), Y.ravel(), Z.ravel()], axis=1).astype(np.float32)

        X, Z = np.meshgrid(xg_plot, zg_plot, indexing='ij')
        Y_fix = np.full_like(X, 0.5)
        pts_y = np.stack([X.ravel(), Y_fix.ravel(), Z.ravel()], axis=1).astype(np.float32)

        X, Y = np.meshgrid(xg_plot, yg_plot, indexing='ij')
        Z_fix = np.full_like(X, 0.5)
        pts_z = np.stack([X.ravel(), Y.ravel(), Z_fix.ravel()], axis=1).astype(np.float32)

        for name, pts, shape, xlabel, ylabel in [
            ('x', pts_x, (n_grid, n_grid), 'y', 'z'),
            ('y', pts_y, (n_grid, n_grid), 'x', 'z'),
            ('z', pts_z, (n_grid, n_grid), 'x', 'y')
        ]:
            u_pred = predict_batched(net, pts).reshape(shape)
            u_true = _u_exact(pts).reshape(shape)
            abs_err = np.abs(u_pred - u_true)

            fig, axes = plt.subplots(1, 3, figsize=(18, 5))
            vm = min(u_true.min(), u_pred.min())
            vx = max(u_true.max(), u_pred.max())
            XX, YY = np.meshgrid(xg_plot, yg_plot, indexing='ij')
            im0 = axes[0].pcolor(XX, YY, u_true, cmap='jet', vmin=vm, vmax=vx, rasterized=True)
            plt.colorbar(im0, ax=axes[0]); axes[0].set_title(f'Exact (slice {name}=0.5)')
            axes[0].set_xlabel(xlabel); axes[0].set_ylabel(ylabel)
            im1 = axes[1].pcolor(XX, YY, u_pred, cmap='jet', vmin=vm, vmax=vx, rasterized=True)
            plt.colorbar(im1, ax=axes[1]); axes[1].set_title(f'Predicted ({method_name})')
            axes[1].set_xlabel(xlabel); axes[1].set_ylabel(ylabel)
            im2 = axes[2].pcolor(XX, YY, abs_err, cmap='jet', rasterized=True)
            plt.colorbar(im2, ax=axes[2]); axes[2].set_title('Absolute Error')
            axes[2].set_xlabel(xlabel); axes[2].set_ylabel(ylabel)
            plt.tight_layout()
            plt.savefig(os.path.join(save_dir, f'1_predictions_slice_{name}.pdf'),
                        dpi=300, format='pdf')
            plt.close()

        fig, ax = plt.subplots(figsize=(10, 6))
        ax.plot(history['loss_r'], label='$\\mathcal{L}_r$')
        ax.plot(history['loss_bc_x'], label='$\\mathcal{L}_{bc,x}$')
        ax.plot(history['loss_bc_y'], label='$\\mathcal{L}_{bc,y}$')
        ax.plot(history['loss_bc_z'], label='$\\mathcal{L}_{bc,z}$')
        ax.set_yscale('log'); ax.set_xlabel('Iterations'); ax.set_ylabel('Loss')
        ax.set_title(f'Loss Curves ({method_name})'); ax.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, '2_loss_curves.pdf'), dpi=300, format='pdf')
        plt.close()

        fig, ax = plt.subplots(figsize=(10, 6))
        ax.plot(history['l2_error'])
        ax.set_yscale('log'); ax.set_xlabel('Iterations')
        ax.set_ylabel('Relative L2 Error')
        ax.set_title(f'L2 Error ({method_name})')
        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, '3_l2_error.pdf'), dpi=300, format='pdf')
        plt.close()

        if cfg['weight_strategy'] != 'equal':
            fig, ax = plt.subplots(figsize=(10, 6))
            ax.plot(history['lambd_bc_x'], label='$\\lambda_{bc,x}$')
            ax.plot(history['lambd_bc_y'], label='$\\lambda_{bc,y}$')
            ax.plot(history['lambd_bc_z'], label='$\\lambda_{bc,z}$')
            ax.set_xlabel('Iterations'); ax.set_ylabel('Weight')
            ax.set_title(f'Learned Loss Weights ({method_name})'); ax.legend()
            plt.tight_layout()
            plt.savefig(os.path.join(save_dir, '4_learned_weights.pdf'),
                        dpi=300, format='pdf')
            plt.close()

        if uv_snapshots:
            fig, axes = plt.subplots(1, 2, figsize=(14, 5))
            epochs_sorted = sorted(uv_snapshots.keys())
            cmap = plt.get_cmap('viridis', len(epochs_sorted))
            for k, ep in enumerate(epochs_sorted):
                U, V = uv_snapshots[ep]
                axes[0].hist(U.flatten(), bins=60, alpha=0.45, color=cmap(k),
                             label=f'epoch {ep}', density=True)
                axes[1].hist(V.flatten(), bins=60, alpha=0.45, color=cmap(k),
                             label=f'epoch {ep}', density=True)
            axes[0].set_title('Encoder U output distribution')
            axes[0].set_xlabel('U value'); axes[0].set_ylabel('density')
            axes[0].legend(fontsize=8)
            axes[1].set_title('Encoder V output distribution')
            axes[1].set_xlabel('V value'); axes[1].set_ylabel('density')
            axes[1].legend(fontsize=8)
            plt.suptitle(f'U/V Output Distributions ({method_name})', y=1.02)
            plt.tight_layout()
            plt.savefig(os.path.join(save_dir, '5_uv_distribution.pdf'),
                        dpi=300, format='pdf', bbox_inches='tight')
            plt.close()

        if len(history['grad_stdr']) > 0:
            g_iters = np.arange(len(history['grad_stdr'])) * I_PRINT
            fig, axes = plt.subplots(2, 2, figsize=(14, 10))

            ax = axes[0, 0]
            ax.semilogy(g_iters, np.maximum(history['grad_stdr'], GRAD_EPS),
                        color='black', lw=2.0, label='Residual $\\mathcal{L}_r$')
            ax.semilogy(g_iters, np.maximum(history['grad_stdbx'], GRAD_EPS),
                        color=BC_COLORS['x'], lw=1.3, label='BC $\\mathcal{L}_{bc,x}$')
            ax.semilogy(g_iters, np.maximum(history['grad_stdby'], GRAD_EPS),
                        color=BC_COLORS['y'], lw=1.3, label='BC $\\mathcal{L}_{bc,y}$')
            ax.semilogy(g_iters, np.maximum(history['grad_stdbz'], GRAD_EPS),
                        color=BC_COLORS['z'], lw=1.3, label='BC $\\mathcal{L}_{bc,z}$')
            ax.set_title('(a) Gradient standard deviation')
            ax.set_xlabel('Iterations'); ax.set_ylabel('Std of $\\nabla_\\theta \\mathcal{L}_i$')
            ax.legend(fontsize=8); ax.grid(True, alpha=0.3, which='both')

            ax = axes[0, 1]
            ax.semilogy(g_iters, np.maximum(history['grad_meanr'], GRAD_EPS),
                        color='black', lw=2.0, label='Residual (mean $|\\nabla\\mathcal{L}_r|$)')
            ax.semilogy(g_iters, np.maximum(history['grad_meanbx'], GRAD_EPS),
                        color=BC_COLORS['x'], lw=1.3,
                        label='BC x: $\\lambda_x\\,\\overline{|\\nabla\\mathcal{L}_{bc,x}|}$')
            ax.semilogy(g_iters, np.maximum(history['grad_meanby'], GRAD_EPS),
                        color=BC_COLORS['y'], lw=1.3,
                        label='BC y: $\\lambda_y\\,\\overline{|\\nabla\\mathcal{L}_{bc,y}|}$')
            ax.semilogy(g_iters, np.maximum(history['grad_meanbz'], GRAD_EPS),
                        color=BC_COLORS['z'], lw=1.3,
                        label='BC z: $\\lambda_z\\,\\overline{|\\nabla\\mathcal{L}_{bc,z}|}$')
            ax.set_title('(b) Effective mean gradient magnitude')
            ax.set_xlabel('Iterations'); ax.set_ylabel('Mean $|\\nabla_\\theta \\mathcal{L}_i|$')
            ax.legend(fontsize=8); ax.grid(True, alpha=0.3, which='both')

            ax = axes[1, 0]
            ax.semilogy(g_iters, np.maximum(history['grad_maxr'], GRAD_EPS),
                        color='black', lw=2.0, label='Residual $\\max|\\nabla\\mathcal{L}_r|$')
            ax.semilogy(g_iters, np.maximum(history['grad_maxbx'], GRAD_EPS),
                        color=BC_COLORS['x'], lw=1.3, label='BC x $\\max|\\lambda_x\\nabla\\mathcal{L}_{bc,x}|$')
            ax.semilogy(g_iters, np.maximum(history['grad_maxby'], GRAD_EPS),
                        color=BC_COLORS['y'], lw=1.3, label='BC y $\\max|\\lambda_y\\nabla\\mathcal{L}_{bc,y}|$')
            ax.semilogy(g_iters, np.maximum(history['grad_maxbz'], GRAD_EPS),
                        color=BC_COLORS['z'], lw=1.3, label='BC z $\\max|\\lambda_z\\nabla\\mathcal{L}_{bc,z}|$')
            ax.set_title('(c) Effective max gradient magnitude')
            ax.set_xlabel('Iterations'); ax.set_ylabel('Max $|\\nabla_\\theta \\mathcal{L}_i|$')
            ax.legend(fontsize=8); ax.grid(True, alpha=0.3, which='both')

            ax = axes[1, 1]
            ax.plot(g_iters, np.maximum(history['grad_kurtr'], GRAD_EPS),
                    color='black', lw=2.0, label='Residual $\\mathcal{L}_r$')
            ax.plot(g_iters, np.maximum(history['grad_kurtbx'], GRAD_EPS),
                    color=BC_COLORS['x'], lw=1.3, label='BC $\\mathcal{L}_{bc,x}$')
            ax.plot(g_iters, np.maximum(history['grad_kurtby'], GRAD_EPS),
                    color=BC_COLORS['y'], lw=1.3, label='BC $\\mathcal{L}_{bc,y}$')
            ax.plot(g_iters, np.maximum(history['grad_kurtbz'], GRAD_EPS),
                    color=BC_COLORS['z'], lw=1.3, label='BC $\\mathcal{L}_{bc,z}$')
            ax.set_title('(d) Gradient kurtosis')
            ax.set_xlabel('Iterations'); ax.set_ylabel('Kurtosis of $\\nabla_\\theta \\mathcal{L}_i$')
            ax.set_yscale('log')
            ax.legend(fontsize=8); ax.grid(True, alpha=0.3, which='both')

            fig.suptitle(f'Gradient Statistics over Training ({method_name})', fontsize=13)
            plt.tight_layout()
            plt.savefig(os.path.join(save_dir, '6_gradient_statistics.pdf'),
                        dpi=300, format='pdf', bbox_inches='tight')
            plt.close()
            print(f"    Saved: 6_gradient_statistics.pdf", flush=True)

        if len(history['grad_stdr']) > 0:
            g_iters = np.arange(len(history['grad_stdr'])) * I_PRINT
            maxr = np.maximum(np.array(history['grad_maxr'], dtype=np.float64), GRAD_EPS)
            meanbx = np.maximum(np.array(history['grad_meanbx'], dtype=np.float64), GRAD_EPS)
            meanby = np.maximum(np.array(history['grad_meanby'], dtype=np.float64), GRAD_EPS)
            meanbz = np.maximum(np.array(history['grad_meanbz'], dtype=np.float64), GRAD_EPS)

            fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

            ax = axes[0]
            ax.semilogy(g_iters, meanbx / maxr, color=BC_COLORS['x'], lw=1.3,
                        label='BC $x$: $\\lambda_x\\overline{|\\nabla\\mathcal{L}_{bc,x}|}/\\max|\\nabla\\mathcal{L}_r|$')
            ax.semilogy(g_iters, meanby / maxr, color=BC_COLORS['y'], lw=1.3,
                        label='BC $y$: $\\lambda_y\\overline{|\\nabla\\mathcal{L}_{bc,y}|}/\\max|\\nabla\\mathcal{L}_r|$')
            ax.semilogy(g_iters, meanbz / maxr, color=BC_COLORS['z'], lw=1.3,
                        label='BC $z$: $\\lambda_z\\overline{|\\nabla\\mathcal{L}_{bc,z}|}/\\max|\\nabla\\mathcal{L}_r|$')
            ax.axhline(1.0, color='gray', ls='--', lw=1.2, label='Balanced target (=1)')
            ax.set_title('(a) Effective gradient balance ratio')
            ax.set_xlabel('Iterations'); ax.set_ylabel('Ratio (target $\\approx 1$)')
            ax.legend(fontsize=7, loc='lower right'); ax.grid(True, alpha=0.3, which='both')

            ax = axes[1]
            ax.semilogy(g_iters, maxr, color='black', lw=2.2,
                        label='Residual $\\max|\\nabla\\mathcal{L}_r|$ (reference)')
            ax.semilogy(g_iters, meanbx, color=BC_COLORS['x'], lw=1.3,
                        label='BC $x$: $\\lambda_x\\overline{|\\nabla\\mathcal{L}_{bc,x}|}$')
            ax.semilogy(g_iters, meanby, color=BC_COLORS['y'], lw=1.3,
                        label='BC $y$: $\\lambda_y\\overline{|\\nabla\\mathcal{L}_{bc,y}|}$')
            ax.semilogy(g_iters, meanbz, color=BC_COLORS['z'], lw=1.3,
                        label='BC $z$: $\\lambda_z\\overline{|\\nabla\\mathcal{L}_{bc,z}|}$')
            ax.set_title('(b) Gradient magnitude matching after balancing')
            ax.set_xlabel('Iterations'); ax.set_ylabel('Effective gradient magnitude')
            ax.legend(fontsize=7, loc='upper left'); ax.grid(True, alpha=0.3, which='both')

            fig.suptitle(f'Dual-Balancing Gradient Balance ({method_name})', fontsize=13)
            plt.tight_layout()
            plt.savefig(os.path.join(save_dir, '7_gradient_balance.pdf'),
                        dpi=300, format='pdf', bbox_inches='tight')
            plt.close()
            print(f"    Saved: 7_gradient_balance.pdf", flush=True)

        save_kwargs = dict(
            final_l2=final_l2, final_mae=final_mae, train_time=train_time,
            n_params=n_params,
            total_optimizer_steps=total_optimizer_steps,
            grad_evals=grad_evals,
            **{k: np.array(v) for k, v in history.items()}
        )
        if uv_snapshots:
            last_ep = max(uv_snapshots.keys())
            save_kwargs['U_final'] = uv_snapshots[last_ep][0]
            save_kwargs['V_final'] = uv_snapshots[last_ep][1]
            save_kwargs['snapshot_epochs'] = np.array(list(uv_snapshots.keys()))
        np.savez(os.path.join(save_dir, 'results.npz'), **save_kwargs)

    try:
        torch.cuda.empty_cache()
    except Exception:
        pass

    return {
        'method': method_name, 'final_l2': final_l2, 'final_mae': final_mae,
        'train_time': train_time, 'n_params': n_params,
        'total_optimizer_steps': total_optimizer_steps,
        'grad_evals': grad_evals,
        'history': history,
    }

def run_gpu_worker(gpu_id: int, task_list: list, done_keys: set):
    global device
    torch.cuda.set_device(gpu_id)
    device = torch.device("cuda")

    try:
        torch.cuda.set_per_process_memory_fraction(0.85, device=device)
    except Exception as e:
        print(f"[GPU{gpu_id}] set_per_process_memory_fraction failed: {e}", flush=True)

    pkl_path = f"{BASE_OUTPUT_DIR}_gpu{gpu_id}_results.pkl"

    all_results = {}
    if os.path.exists(pkl_path):
        try:
            with open(pkl_path, "rb") as f:
                all_results = pickle.load(f)
            print(f"[GPU{gpu_id}] Loaded {len(all_results)} historical result groups from {pkl_path}", flush=True)
        except Exception as e:
            print(f"[GPU{gpu_id}] Failed to load pickle: {e}", flush=True)
            all_results = {}

    print(f"[GPU{gpu_id}] Process started, tasks={len(task_list)}, globally completed keys={len(done_keys)}",
          flush=True)

    for seed, round_idx in task_list:
        actual_seed = seed + round_idx
        run_tag = f"seed{seed}_round{round_idx}"
        print(f"\n[GPU{gpu_id}] {'#'*70}", flush=True)
        print(f"[GPU{gpu_id}] # SEED = {seed} | ROUND = {round_idx}/{ROUNDS_PER_SEED} | actual_seed = {actual_seed}", flush=True)
        print(f"[GPU{gpu_id}] {'#'*70}", flush=True)

        output_dir_run = f"{BASE_OUTPUT_DIR}_{run_tag}"
        os.makedirs(output_dir_run, exist_ok=True)

        for method_name in METHODS.keys():
            key = f"{method_name}_{run_tag}"

            if key in done_keys:
                print(f"[GPU{gpu_id}] Skipping completed: {key}", flush=True)
                continue
            if key in all_results and all_results[key] is not None:
                print(f"[GPU{gpu_id}] Local pickle already completed: {key}", flush=True)
                continue

            save_dir = os.path.join(output_dir_run, method_name)
            try:
                result = train_method(
                    method_name, run_id=round_idx,
                    save_dir=save_dir, seed=actual_seed
                )
                all_results[key] = result
            except torch.cuda.OutOfMemoryError as e:
                print(f"[GPU{gpu_id}] OOM skipping {key}: {e}", flush=True)
                try:
                    torch.cuda.empty_cache()
                except Exception:
                    pass
                all_results[key] = None
            except Exception as e:
                print(f"[GPU{gpu_id}] Skipping due to exception {key}: {type(e).__name__}: {e}", flush=True)
                all_results[key] = None

            try:
                with open(pkl_path, "wb") as f:
                    pickle.dump(all_results, f, protocol=4)
            except Exception as e:
                print(f"[GPU{gpu_id}] Failed to save pickle: {e}", flush=True)

    print(f"[GPU{gpu_id}] All tasks processed", flush=True)
    return all_results

def _safe_worker(args):
    gpu_id, task_list, done_keys = args
    try:
        return run_gpu_worker(gpu_id, task_list, done_keys)
    except Exception as e:
        print(f"[GPU{gpu_id}] worker crashed entirely: {type(e).__name__}: {e}", flush=True)
        pkl_path = f"{BASE_OUTPUT_DIR}_gpu{gpu_id}_results.pkl"
        try:
            with open(pkl_path, "rb") as f:
                return pickle.load(f)
        except Exception:
            return {}


def balance_index_from_history(h):
    try:
        maxr = np.asarray(h['grad_maxr'], dtype=np.float64)
        mbx = np.asarray(h['grad_meanbx'], dtype=np.float64)
        mby = np.asarray(h['grad_meanby'], dtype=np.float64)
        mbz = np.asarray(h['grad_meanbz'], dtype=np.float64)
    except (KeyError, TypeError):
        return None
    if maxr is None or len(maxr) == 0:
        return None
    eff = (mbx + mby + mbz) / 3.0
    return eff / np.maximum(maxr, GRAD_EPS)

def main():
    if not torch.cuda.is_available():
        raise RuntimeError("No available CUDA device detected")

    gpu_count = torch.cuda.device_count()

    all_results = {}
    for pkl in sorted(glob.glob(f"{BASE_OUTPUT_DIR}_gpu*_results.pkl")):
        try:
            with open(pkl, "rb") as f:
                d = pickle.load(f)
            n_new = 0
            for k, v in d.items():
                if v is not None and k not in all_results:
                    all_results[k] = v
                    n_new += 1
            print(f"Loaded {pkl}: {len(d)} groups, newly merged {n_new} groups")
        except Exception as e:
            print(f"Failed to load {pkl}: {e}")
    done_keys = set(all_results.keys())

    print(f"=" * 80)
    print(f"Multi-GPU ablation experiment started: detected {gpu_count} available GPU(s)")
    print(f"Seed list: {SEEDS}")
    print(f"Each seed contains {len(METHODS)} methods x {ROUNDS_PER_SEED} rounds")
    print(f"Restored completed results from disk: {len(done_keys)} groups")
    print(f"=" * 80 + "\n", flush=True)

    all_tasks = [(seed, r) for seed in SEEDS
                 for r in range(1, ROUNDS_PER_SEED + 1)]
    total_tasks = len(all_tasks)
    print(f"Total tasks: {total_tasks} = {len(SEEDS)} seeds × {ROUNDS_PER_SEED} rounds")

    gpu_task_lists = [[] for _ in range(gpu_count)]
    for i, task in enumerate(all_tasks):
        gpu_task_lists[i % gpu_count].append(task)

    tasks = []
    for gpu_id in range(gpu_count):
        if gpu_task_lists[gpu_id]:
            tasks.append((gpu_id, gpu_task_lists[gpu_id], done_keys))
            seeds_in_this_gpu = sorted(set(s for s, _ in gpu_task_lists[gpu_id]))
            print(f"GPU {gpu_id} assigned tasks: {len(gpu_task_lists[gpu_id])}"
                  f"(from seeds {seeds_in_this_gpu})")
    print(flush=True)

    mp.set_start_method('spawn', force=True)
    n_alive = 0
    with mp.Pool(processes=len(tasks)) as pool:
        for res in pool.imap_unordered(_safe_worker, tasks):
            if res:
                all_results.update(res)
                n_alive += 1
                print(f"[main] Received one worker result, current total {len(all_results)} groups "
                      f"({n_alive}/{len(tasks)} workers returned)", flush=True)

    print(f"\nAll GPU tasks completed, collected {len(all_results)} groups of experimental results\n", flush=True)

    print("\n" + "=" * 80)
    print("SPECTRUM COMPARISON skipped (3D problem)")
    print("=" * 80)


    print("\n" + "=" * 95)
    print(f"PER-SEED STATISTICS (mean ± std over {ROUNDS_PER_SEED} rounds per seed)")
    print("=" * 95)
    by_seed_stats = {}
    for seed in SEEDS:
        by_seed_stats[seed] = {}
        header = (f"{'Method':<22} {'L2 mean':<14} {'L2 std':<14} "
                  f"{'MAE mean':<14} {'MAE std':<14} {'Time(s)':<10}")
        print(f"\n--- seed = {seed} ---")
        print(header)
        print("-" * len(header))
        for method_name in METHODS.keys():
            l2_list, mae_list, t_list = [], [], []
            for round_idx in range(1, ROUNDS_PER_SEED + 1):
                key = f"{method_name}_seed{seed}_round{round_idx}"
                r = all_results.get(key)
                if r is not None:
                    l2_list.append(r['final_l2'])
                    mae_list.append(r['final_mae'])
                    t_list.append(r['train_time'])
            if not l2_list:
                continue
            st = {
                'l2_mean': float(np.mean(l2_list)),
                'l2_std':  float(np.std(l2_list)),
                'mae_mean': float(np.mean(mae_list)),
                'mae_std':  float(np.std(mae_list)),
                'time_mean': float(np.mean(t_list)),
                'time_std':  float(np.std(t_list)),
            }
            by_seed_stats[seed][method_name] = st
            print(f"{method_name:<22} {st['l2_mean']:<14.6e} {st['l2_std']:<14.6e} "
                  f"{st['mae_mean']:<14.6e} {st['mae_std']:<14.6e} "
                  f"{st['time_mean']:<10.1f}")


    print("\n" + "=" * 95)
    print(f"OVERALL STATISTICS ({len(SEEDS)} seeds × {ROUNDS_PER_SEED} rounds "
          f"= {len(SEEDS)*ROUNDS_PER_SEED} runs per method)")
    print("=" * 95)
    method_stats = {}
    header = (f"{'Method':<22} {'L2 mean':<14} {'L2 std':<14} "
              f"{'MAE mean':<14} {'MAE std':<14} {'Time(s)':<10}")
    print(header)
    print("-" * len(header))
    for method_name in METHODS.keys():
        l2_list, mae_list, t_list, params_list = [], [], [], []
        for seed in SEEDS:
            for round_idx in range(1, ROUNDS_PER_SEED + 1):
                key = f"{method_name}_seed{seed}_round{round_idx}"
                r = all_results.get(key)
                if r is not None:
                    l2_list.append(r['final_l2'])
                    mae_list.append(r['final_mae'])
                    t_list.append(r['train_time'])
                    if r.get('n_params') is not None:
                        params_list.append(r['n_params'])
        if not l2_list:
            continue
        method_stats[method_name] = {
            'l2_mean': float(np.mean(l2_list)),
            'l2_std':  float(np.std(l2_list)),
            'mae_mean': float(np.mean(mae_list)),
            'mae_std':  float(np.std(mae_list)),
            'time_mean': float(np.mean(t_list)),
            'time_std':  float(np.std(t_list)),
            'n_params': int(params_list[0]) if params_list else -1,
        }
        st = method_stats[method_name]
        print(f"{method_name:<22} {st['l2_mean']:<14.6e} {st['l2_std']:<14.6e} "
              f"{st['mae_mean']:<14.6e} {st['mae_std']:<14.6e} "
              f"{st['time_mean']:<10.1f}")

    csv_by_seed = BASE_OUTPUT_DIR + "_statistics_by_seed.csv"
    with open(csv_by_seed, 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['seed', 'method', 'l2_mean', 'l2_std',
                    'mae_mean', 'mae_std', 'time_mean', 'time_std'])
        for seed in SEEDS:
            for m, st in by_seed_stats[seed].items():
                w.writerow([seed, m, st['l2_mean'], st['l2_std'],
                            st['mae_mean'], st['mae_std'],
                            st['time_mean'], st['time_std']])
    print(f"\nPer-seed statistics saved to: {csv_by_seed}")

    csv_overall = BASE_OUTPUT_DIR + "_statistics_overall.csv"
    with open(csv_overall, 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['method', 'l2_mean', 'l2_std', 'mae_mean', 'mae_std',
                    'time_mean', 'time_std', 'n_params'])
        for m, st in method_stats.items():
            w.writerow([m, st['l2_mean'], st['l2_std'], st['mae_mean'],
                        st['mae_std'], st['time_mean'], st['time_std'],
                        st.get('n_params', -1)])
    print(f"Overall statistics saved to: {csv_overall}")

    for seed in SEEDS:
        fig, ax = plt.subplots(figsize=(12, 7))
        for method_name in METHODS.keys():
            histories = []
            for round_idx in range(1, ROUNDS_PER_SEED + 1):
                key = f"{method_name}_seed{seed}_round{round_idx}"
                r = all_results.get(key)
                if r is not None and 'history' in r:
                    histories.append(np.array(r['history']['l2_error']))
            if histories:
                min_len = min(len(h) for h in histories)
                H = np.stack([h[:min_len] for h in histories])
                mean = H.mean(axis=0)
                std = H.std(axis=0)
                iters = np.arange(min_len)
                c = COLORS.get(method_name, 'k')
                ax.plot(iters, mean, label=method_name, color=c, alpha=0.9)
                ax.fill_between(iters, mean - std, mean + std, alpha=0.15, color=c)
        ax.set_xlabel('Iterations (×100)')
        ax.set_ylabel('Relative L2 Error')
        ax.set_title(f'L2 Error Convergence — seed = {seed} (mean ± std over {ROUNDS_PER_SEED} rounds)')
        ax.set_yscale('log')
        ax.legend(fontsize=8, ncol=2, loc='best')
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        out = f"{BASE_OUTPUT_DIR}_l2_error_seed{seed}.pdf"
        plt.savefig(out, dpi=300, format='pdf')
        plt.close()
        print(f"Per-seed L2 error plot saved: {out}")

    for seed in SEEDS:
        fig, ax = plt.subplots(figsize=(12, 7))
        plotted_any = False
        for method_name in METHODS.keys():
            bal_curves = []
            for round_idx in range(1, ROUNDS_PER_SEED + 1):
                key = f"{method_name}_seed{seed}_round{round_idx}"
                r = all_results.get(key)
                if r is not None and 'history' in r:
                    b = balance_index_from_history(r['history'])
                    if b is not None:
                        bal_curves.append(b)
            if not bal_curves:
                continue
            min_len = min(len(b) for b in bal_curves)
            B = np.stack([b[:min_len] for b in bal_curves])
            mean = B.mean(axis=0)
            std = B.std(axis=0)
            iters = np.arange(min_len) * I_PRINT
            c = COLORS.get(method_name, 'k')
            ax.plot(iters, mean, label=method_name, color=c, alpha=0.9, lw=1.4)
            ax.fill_between(iters,
                            np.maximum(mean - std, GRAD_EPS),
                            mean + std, alpha=0.12, color=c)
            plotted_any = True
        if plotted_any:
            ax.axhline(1.0, color='black', ls='--', lw=1.3, label='Balanced target (=1)')
            ax.set_yscale('log')
            ax.set_xlabel('Iterations')
            ax.set_ylabel(r'Gradient balance index  $\frac{1}{3}\sum_i \lambda_i\,\overline{|\nabla\mathcal{L}_{bc,i}|}\,/\,\max|\nabla\mathcal{L}_r|$')
            ax.set_title(f'Gradient Balance Index — seed = {seed} '
                         f'(mean ± std over {ROUNDS_PER_SEED} rounds)')
            ax.legend(fontsize=8, ncol=2, loc='best')
            ax.grid(True, alpha=0.3, which='both')
            plt.tight_layout()
            out = f"{BASE_OUTPUT_DIR}_gradient_balance_seed{seed}.pdf"
            plt.savefig(out, dpi=300, format='pdf')
            print(f"Per-seed gradient balance plot saved: {out}")
        plt.close()

    names = [m for m in METHODS.keys() if m in method_stats]
    means = [method_stats[m]['l2_mean'] for m in names]
    stds = [method_stats[m]['l2_std'] for m in names]
    bar_colors = [COLORS.get(m, 'k') for m in names]
    fig, ax = plt.subplots(figsize=(14, 7))
    x_pos = np.arange(len(names))
    ax.bar(x_pos, means, yerr=stds, color=bar_colors, alpha=0.75,
           capsize=5, edgecolor='black', linewidth=0.6)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(names, rotation=45, ha='right', fontsize=9)
    ax.set_ylabel('Mean Final Relative L2 Error')
    ax.set_title(f'Mean Final L2 Error over {len(SEEDS)} seeds × {ROUNDS_PER_SEED} rounds (mean ± std)')
    ax.set_yscale('log')
    ax.grid(True, alpha=0.3, axis='y')
    for i, (m, s) in enumerate(zip(means, stds)):
        ax.text(i, m * 1.05, f'{m:.2e}', ha='center', fontsize=7, color='black')
    plt.tight_layout()
    cmp_pdf = BASE_OUTPUT_DIR + "_comparison.pdf"
    plt.savefig(cmp_pdf, dpi=300, format='pdf')
    plt.close()
    print(f"Overall comparison plot saved to: {cmp_pdf}")


    fig, ax = plt.subplots(figsize=(14, 7))
    data = []
    for m in names:
        vals = []
        for seed in SEEDS:
            for round_idx in range(1, ROUNDS_PER_SEED + 1):
                key = f"{m}_seed{seed}_round{round_idx}"
                r = all_results.get(key)
                if r is not None:
                    vals.append(r['final_l2'])
        data.append(vals)
    bp = ax.boxplot(data, patch_artist=True, showmeans=True)
    for patch, m in zip(bp['boxes'], names):
        patch.set_facecolor(COLORS.get(m, 'k'))
        patch.set_alpha(0.6)
    ax.set_xticks(np.arange(1, len(names) + 1))
    ax.set_xticklabels(names, rotation=45, ha='right', fontsize=9)
    ax.set_ylabel('Final Relative L2 Error')
    ax.set_title(f'Distribution of Final L2 Errors across {len(SEEDS)} seeds × {ROUNDS_PER_SEED} rounds')
    ax.set_yscale('log')
    ax.grid(True, alpha=0.3, axis='y')
    plt.tight_layout()
    box_pdf = BASE_OUTPUT_DIR + "_boxplot.pdf"
    plt.savefig(box_pdf, dpi=300, format='pdf')
    plt.close()
    print(f"Boxplot saved to: {box_pdf}")

    print("\n" + "=" * 80)
    print("All experiments and statistical analysis completed!")
    print("=" * 80)

if __name__ == '__main__':
    main()
