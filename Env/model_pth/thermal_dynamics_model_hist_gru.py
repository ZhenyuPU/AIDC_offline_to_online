import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import curve_fit
from sklearn.metrics import r2_score, mean_squared_error
import torch.nn.utils.parametrize as P


class DCThermalModel(nn.Module):
    def __init__(self, config, device):
        super(DCThermalModel, self).__init__()
        self.device = device
        self.rho_air = config['DCThermal']['rho_air']
        self.rho_wat = config['DCThermal']['rho_wat']
        self.c_wat = config['DCThermal']['c_wat']
        self.c_p = config['DCThermal']['c_p']
        self.v = config['DCThermal']['v']
        self.N = config['DCThermal']['N']
        self.M = config['DCThermal']['M']
        
        self.T = config['Train']['T'] 
        
        self.hid_dim = 64
        # ====== 可学习参数 ======
        self.eta_rack = nn.Parameter(torch.tensor(0.95, dtype=torch.float32))           # 散热功率比例系数
        self.dim = self.N + self.M
        self.sigmoid = nn.Sigmoid()

        
        # ================ RDHx ================
        self.Pr_wat = 6
        self.Pr_air = 0.7
        self.mu_wat = 1e-3
        self.mu_air = 1.8e-5 
        
        self.k_wat = 0.60
        self.k_air = 0.026
        
        # ================ Rack Parameters ================
        # # raw
        # self.D_wat_ = nn.Parameter(torch.tensor(25.4e-3, dtype=torch.float32) ) # 9.52e-3
        # self.D_air_ = nn.Parameter(torch.tensor(0.020, dtype=torch.float32) )
        # self.A_rack_ = nn.Parameter(torch.tensor(0.6, dtype=torch.float32))   # m^2 0.138 
        
        # new
        self.D_wat_ = nn.Parameter(torch.tensor(9.52e-3, dtype=torch.float32))
        self.D_air_ = nn.Parameter(torch.tensor(5e-3, dtype=torch.float32))
        self.A_rack_ = nn.Parameter(torch.tensor(1.0, dtype=torch.float32))
        
        self.A_wat_ = nn.Parameter(torch.tensor(2.5, dtype=torch.float32))
        self.A_air_ = nn.Parameter(torch.tensor(60.0, dtype=torch.float32))
        self.use_crac_hard_bound = False
        self._build()
        
        self.beta_rack_param = nn.Parameter(torch.ones(self.N))
        self.beta_crac_param = nn.Parameter(torch.ones(self.M))
        
    def _build(self):
        # input: fan_speed(M) + P_rack(N)
        fan_emb_dim = 6
        power_emb_dim = 49
        # 不同物理量分别进行特征映射
        self.fan_embedding = nn.Sequential(
            nn.Linear(self.M, fan_emb_dim),
            nn.Sigmoid(),
        )

        self.power_embedding = nn.Sequential(
            nn.Linear(self.N*2, power_emb_dim),
            nn.Sigmoid(),
        )
        
        x_enc_dim = 16
        # self.x_encoder = nn.Sequential(
        #     nn.Linear(self.M + self.N*2, x_enc_dim),
        #     nn.Sigmoid(),
        #     # nn.Linear(x_enc_dim, x_enc_dim),
        #     # nn.Sigmoid(),
        # )
        
        self.x_encoder = nn.Sequential(
            nn.Linear(self.M * 2 + 2 + self.N, x_enc_dim),
            nn.LayerNorm(x_enc_dim),
            nn.Sigmoid(),
            nn.Dropout(0.2),

            nn.Linear(x_enc_dim, x_enc_dim),
            nn.LayerNorm(x_enc_dim),
            nn.Sigmoid(),
            nn.Dropout(0.2),
        )
    
        airflow_in_dim = x_enc_dim  #self.M + self.N 

        # GRU encoder for fan_speed history: [B, T, M] -> [B, hid_dim]
        self.airflow_encoder = nn.GRU(
            input_size=airflow_in_dim,
            hidden_size=self.hid_dim,
            num_layers=1,
            batch_first=True,
            # dropout=0.2
        )
        
        # self.airflow_encoder = nn.Sequential(
        #     nn.Linear(airflow_in_dim, self.hid_dim),
        #     nn.Sigmoid(),
        #     nn.Linear(self.hid_dim, self.hid_dim),
        #     nn.Sigmoid(),
        # )

        # alpha dimensions
        self.alpha_s_in_dim  = self.N * self.M   # [N, M]
        self.alpha_r_in_dim  = self.N * self.N   # [N, N]
        self.alpha_s_ret_dim = self.M * self.M   # [M, M]
        self.alpha_r_ret_dim = self.M * self.N   # [M, N]

        self.alpha_total_dim = (
            self.alpha_s_in_dim
            + self.alpha_r_in_dim
            + self.alpha_s_ret_dim
            + self.alpha_r_ret_dim
        )
        
        self.nn_power = nn.Sequential(
            nn.Linear(self.N, 1),
            nn.Sigmoid(),
            # nn.Linear(self.hid_dim, 1),
        )
        
        self.gru_power = nn.GRU(
            input_size=self.N,
            hidden_size=self.hid_dim,
            num_layers=1,
            batch_first=True,
            # nn.Linear(self.hid_dim, 1),
        )

        # one head outputs all alpha terms
        self.alpha_head = nn.Sequential(
            # nn.Linear(self.hid_dim, self.hid_dim),
            # nn.Sigmoid(),
            # nn.Linear(self.hid_dim, self.hid_dim),
            # nn.Sigmoid(),
            nn.Linear(self.hid_dim, self.alpha_total_dim),
            nn.Sigmoid(),
        )
        
        self.alpha_s_in = nn.Sequential(
            nn.Linear(airflow_in_dim, self.hid_dim),
            nn.Sigmoid(),
            # nn.Linear(self.hid_dim, self.hid_dim),
            # nn.Sigmoid(),
            nn.Linear(self.hid_dim, self.alpha_s_in_dim),
            nn.Sigmoid(),
        )
        self.alpha_r_in = nn.Sequential(
            nn.Linear(airflow_in_dim, self.hid_dim),
            nn.Sigmoid(),
            # nn.Linear(self.hid_dim, self.hid_dim),
            # nn.Sigmoid(),
            nn.Linear(self.hid_dim, self.alpha_r_in_dim),
            nn.Sigmoid(),
        )
        self.alpha_s_ret = nn.Sequential(
            nn.Linear(airflow_in_dim, self.hid_dim),
            nn.Sigmoid(),
            # nn.Linear(self.hid_dim, self.hid_dim),
            # nn.Sigmoid(),
            nn.Linear(self.hid_dim, self.alpha_s_ret_dim),
            nn.Sigmoid(),
        )
        self.alpha_r_ret = nn.Sequential(
            nn.Linear(airflow_in_dim, self.hid_dim),
            nn.Sigmoid(),
            # nn.Linear(self.hid_dim, self.hid_dim),
            # nn.Sigmoid(),
            nn.Linear(self.hid_dim, self.alpha_r_ret_dim),
            nn.Sigmoid(),
        )

        # beta_rack: [N], beta_crac: [M]
        self.beta_head = nn.Sequential(
            # nn.Linear(airflow_in_dim, self.hid_dim),
            # nn.ReLU(),
            # nn.Linear(self.hid_dim, self.hid_dim),
            # nn.ReLU(),
            nn.Linear(self.hid_dim, self.N + self.M),
            nn.Softplus(),
        )

        # beta bounds, kg/s
        # 这两个范围要根据你的系统尺度调
        self.beta_rack_min = 1e-4
        self.beta_rack_max = 10.0

        self.beta_crac_min = 1e-4
        self.beta_crac_max = 10.0
      
    
    def Re_calculation(self, rho, v, D, mu):
        return rho * v * D / mu

    def fraction_factor(self, Re):
        return (0.79 * torch.log(Re) - 1.64) ** (-2)

    
    def Nu_calculation(self, f, Pr, Re, mode = 'wat'):
        # Nu = 0.023 * Re**0.8 * Pr ** 0.4
        if mode == 'wat':
            Nu_turb = (f / 8) * (Re - 1000) * Pr / (1 + 12.7 * (f / 8)**0.5 * (Pr**(2/3) - 1))
            Nu_laminar = torch.tensor(4.36, dtype=Re.dtype, device=Re.device) 
            Nu = torch.where(Re >= 2300, Nu_turb, Nu_laminar)
        elif mode == 'air':
            Nu = 0.664 * Re ** 0.5 * Pr ** (1/3)
        return Nu
    
    
    def transfer_coef(self, k, Nu, D):
        return k * Nu / D
    
    def heat_epsilon(self, C_r, NTU, C_a, C_w):
        # epsilon = torch.where(
        #     C_a < C_w,
        #     1 - torch.exp((torch.exp(- C_r * NTU) - 1) / (C_r + 1e-6)),  # case C_a < C_w
        #     1 / (C_r + 1e-6) * (1 - torch.exp(- C_r * (1 - torch.exp(- NTU))))  # case C_a >= C_w
        # )
        epsilon = 1 - torch.exp( (NTU**0.22 / (C_r + 1e-6)) * (torch.exp(- C_r * NTU**0.78) - 1) )
        return epsilon
    
    def airflow_coeff(self, fan_speed, P_rack, fan_speed_hist, power_rack_hist, T_r_in_hist, T_air_sup_hist, T_wat_sup_hist, V_wat_hist):
        B = fan_speed.shape[0]
        eps = 1e-8
        # x_power = self.nn_power(power_rack_hist / 100)
        fan_norm = fan_speed_hist / 100.0
        power_norm = power_rack_hist / 100.0
        T_r_in_norm = T_r_in_hist / 100.0
        T_air_sup_norm = T_air_sup_hist / 100.0
        T_wat_sup_norm = T_wat_sup_hist / 100.0
        V_wat_norm = V_wat_hist / 100.0
        # [B, T, fan_emb_dim]
        # fan_feature = self.fan_embedding(fan_norm)
        # [B, T, power_emb_dim]
        # x_p_T = torch.cat([power_norm, T_r_in_norm], dim=-1)
        # power_feature = self.power_embedding(x_p_T)
        
        # x = torch.cat([fan_norm, power_norm, T_r_in_norm], dim=-1)
        x = torch.cat([T_air_sup_norm, fan_norm, T_wat_sup_norm,  V_wat_norm, power_norm], dim=-1)
        
        # output, h_power = self.gru_power(torch.cat([power_rack_hist / 100.0], dim=-1))
        # x_power = h_power[-1]
        # x = torch.cat([fan_speed_hist / 100.0], dim=-1)  # [B, T, M + N]
        # fan_mean = fan_speed_hist.mean(dim=1, keepdim=True)   # [B,1,M]
        # fan_std  = fan_speed_hist.std(dim=1, keepdim=True) + 1e-6
        # fan_hist_norm = (fan_speed_hist - fan_mean) / fan_std  # 局部z-score
        # x = fan_speed_hist / 100.0          # [B, T, M]
        x = self.x_encoder(x)
        output, h_n = self.airflow_encoder(x)
        # use final hidden state
        z = h_n[-1]                      # [B, hid_dim]
        
        # z = self.airflow_encoder(x.squeeze(1))
        
        # =========================
        # alpha output  获得风量分配比例
        # =========================
        # z = torch.cat([z, x_power], dim=-1)
        alpha_all = self.alpha_head(z)
        s0 = 0
        # s1 = s0 + self.alpha_s_in_dim
        # s2 = s1 + self.alpha_r_in_dim
        # s3 = s2 + self.alpha_s_ret_dim
        # s4 = s3 + self.alpha_r_ret_dim

        s1 = s0 + self.alpha_r_in_dim
        s2 = s1 + self.alpha_s_in_dim
        s3 = s2 + self.alpha_r_ret_dim
        s4 = s3 + self.alpha_s_ret_dim
        
        alpha_r_in = alpha_all[:, s0:s1].view(B, self.N, self.N)        # dot{m}^r_{i,j} * Delta t / m^r_i        i \in [0, N]   j \in [0, N]
        alpha_s_in = alpha_all[:, s1:s2].view(B, self.N, self.M)        # dot{m}^s_{i,j} * Delta t / m^r_i        i \in [0, N]   j \in [0, M]
        alpha_r_ret = alpha_all[:, s2:s3].view(B, self.M, self.N)       # dot{m}^r_{k,j} * Delta t / m^c_k        k \in [0, M]   j \in [0, N]
        alpha_s_ret = alpha_all[:, s3:s4].view(B, self.M, self.M)       # dot{m}^s_{k,j} * Delta t / m^c_k        k \in [0, M]   j \in [0, M]
        
        # alpha_r_in = self.alpha_r_in(z).view(B, self.N, self.N)
        # alpha_s_in = self.alpha_s_in(z).view(B, self.N, self.M)
        # alpha_r_ret = self.alpha_r_ret(z).view(B, self.M, self.N)
        # alpha_s_ret = self.alpha_s_ret(z).view(B, self.M, self.M)

        # =========================
        # beta output  m_i  对应节点等效质量
        # =========================
        beta_all = self.beta_head(z) 

        beta_rack = beta_all[:, :self.N].view(B, 1, self.N)     # m^r_i / Delta t
        beta_crac = beta_all[:, self.N:].view(B, 1, self.M)     # m^c_k

        # beta_rack_fixed = F.softplus(self.beta_rack_param)
        # beta_crac_fixed = F.softplus(self.beta_crac_param)
                
        # beta_rack = beta_rack_fixed.view(1, 1, self.N).expand(B, -1, -1)
        # beta_crac = beta_crac_fixed.view(1, 1, self.M).expand(B, -1, -1)
        
        # # # =========================
        # # # recover mass flow rates
        # # # dot(m)_ij = alpha_ij * beta_i
        # # # =========================
        beta_rack_i = beta_rack.transpose(1, 2)  # [B, N, 1]    m^r_i
        beta_crac_k = beta_crac.transpose(1, 2)  # [B, M, 1]    m^c_k


        mdot_s_in = alpha_s_in * beta_rack_i       # [B, N, M]      dot{m}^s_{i,j}
        mdot_r_in = alpha_r_in * beta_rack_i       # [B, N, N]      dot{m}^r_{i,j}

        mdot_s_ret = alpha_s_ret * beta_crac_k     # [B, M, M]      dot{m}^s_{k,j}
        mdot_r_ret = alpha_r_ret * beta_crac_k     # [B, M, N]      dot{m}^r_{k,j}

        # =========================
        # rack/RDHx air mass flow
        # =========================
        m_rack = mdot_s_in.sum(dim=2) + mdot_r_in.sum(dim=2)  # [B, N]          \sum_j^M dot{m}^s_{i,j} + dot{m}^r_{i,j}  = dot{m}^s_i
        # m_rack = self.beta_head(z)
        m_rack = m_rack.unsqueeze(1)                          # [B, 1, N]       
        m_rack = torch.clamp(m_rack, min=0.1, max = 10)

        return {
            "alpha_s_in": alpha_s_in,
            "alpha_r_in": alpha_r_in,
            "alpha_s_ret": alpha_s_ret,
            "alpha_r_ret": alpha_r_ret,
            # "beta_rack": beta_rack,
            # "beta_crac": beta_crac,
            # "mdot_s_in": mdot_s_in,
            # "mdot_r_in": mdot_r_in,
            # "mdot_s_ret": mdot_s_ret,
            # "mdot_r_ret": mdot_r_ret,
            "m_rack": m_rack,
        }
        
    
    
    
    def build_AB_no_out(self, alpha_s_in, alpha_r_in, alpha_s_ret, alpha_r_ret, m_rack, device, dtype):
        """
        alpha_s_in:  [B, N, M] = dot(m)^s_ij * dt / m_i^r
        alpha_r_in:  [B, N, N] = dot(m)^r_ij * dt / m_i^r
        alpha_s_ret: [B, M, M] = dot(m)^s_kj * dt / m_k^c
        alpha_r_ret: [B, M, N] = dot(m)^r_kj * dt / m_k^c
        m_rack:      [B, 1, N] = dot(m)^r_j, 用于 Q/(cp * dot(m)^r_j)

        返回:
        A: [B, N+M, N+M]
        B: [B, N+M, 2M+N]
        对应 U = [T_s, V_s, Q]
        """
        eps = 1e-8
        Batch = alpha_s_in.shape[0]

        # ============================================================
        # A 矩阵
        # 状态 T = [T_in, T_ret]
        # ============================================================

        # -------------------------
        # A11: T_in -> T_in
        # A11 = diag(-sum_j alpha_s_in_ij - sum_j alpha_r_in_ij) + alpha_r_in
        # -------------------------
        diag_in = -(alpha_s_in.sum(dim=2) + alpha_r_in.sum(dim=2))  # [B, N]   sum_j ( dot{m}^r_{i,j} * Delta t / m^r_i + dot{m}^s_{i,j} * Delta t / m^r_i )
        A11 = alpha_r_in.clone()  # [B, N, N]                                  dot{m}^r_{i,j} * Delta t / m^r_i
        idx_n = torch.arange(self.N, device=device)
        diag_A11 = A11[:, idx_n, idx_n] + diag_in
        # 再限制最终对角线
        if getattr(self, "use_crac_hard_bound", False):
            diag_A11 = torch.clamp(diag_A11, min=-1.0, max=-1e-8)
            
        A11[:, idx_n, idx_n] = diag_A11
        
        # -------------------------
        # A12: T_ret -> T_in
        # 图中为 0
        # -------------------------
        A12 = torch.zeros(Batch, self.N, self.M, device=device, dtype=dtype)

        # -------------------------
        # A21: T_in -> T_ret
        # A21 = alpha_r_ret
        # -------------------------
        A21 = alpha_r_ret  # [B, M, N]                  dot{m}^r_{k,j} * Delta t / m^c_k

        # -------------------------
        # A22: T_ret -> T_ret
        # A22 = diag(-sum_j alpha_s_ret_kj - sum_j alpha_r_ret_kj)
        # -------------------------
        diag_ret = -(alpha_s_ret.sum(dim=2) + alpha_r_ret.sum(dim=2))  # [B, M]        sum_j ( dot{m}^r_{k,j} * Delta t / m^c_k + dot{m}^s_{k,j} * Delta t / m^c_k )
        
        if getattr(self, "use_crac_hard_bound", False):
            diag_ret = torch.clamp(diag_ret, min=-1.0, max=-1e-8)
            
        # diag_ret = torch.clamp(diag_ret, min=-1.0, max=-1e-8)
        A22 = torch.zeros(Batch, self.M, self.M, device=device, dtype=dtype)
        idx_m = torch.arange(self.M, device=device)
        A22[:, idx_m, idx_m] = diag_ret 

        A = torch.cat(
            [
                torch.cat([A11, A12], dim=-1),
                torch.cat([A21, A22], dim=-1),
            ],
            dim=1,
        )  # [B, N+M, N+M]

        # ============================================================
        # B 矩阵
        # U = [T_s, V_s, Q]
        # ============================================================

        # -------------------------
        # B_Ts
        # 上半部分: alpha_s_in
        # 下半部分: alpha_s_ret
        # -------------------------
        B_Ts = torch.cat([alpha_s_in, alpha_s_ret], dim=1)  # [B, N+M, M]

        # -------------------------
        # B_Vs
        # 图中这一列为 0。
        # 因为 V_s 已经进入网络，用来生成 alpha；
        # 不再作为线性输入直接作用于温度。
        # -------------------------
        B_Vs = torch.zeros(Batch, self.dim, self.M, device=device, dtype=dtype)  # [B, N+M, M]

        # -------------------------
        # B_Q
        # B_Q_in[i,j]  = alpha_r_in[i,j]  / (c_p * dot(m)^r_j)
        # B_Q_ret[k,j] = alpha_r_ret[k,j] / (c_p * dot(m)^r_j)
        # -------------------------
        denom_q = self.c_p * m_rack + eps  # [B, 1, N]
        B_Q_in = alpha_r_in / denom_q       # [B, N, N]
        B_Q_ret = alpha_r_ret / denom_q     # [B, M, N]
        B_Q = torch.cat([B_Q_in, B_Q_ret], dim=1)  # [B, N+M, N]

        B = torch.cat(
            [B_Ts, B_Vs, B_Q],
            dim=-1,
        )  # [B, N+M, 2M+N]

        return A, B

    def forward_one_step(self, P_rack_t, V_wat_t, T_r_in_t, T_c_in_t, T_air_sup_t, T_wat_sup_t, fan_speed_t, fan_speed_hist, power_rack_hist, T_r_in_hist, T_air_sup_hist, T_wat_sup_hist, V_wat_hist):
        """
        单步预测。

        P_rack_t:    [B, 1, N]
        V_wat_t:     [B, 1, 1]
        T_r_in_t:    [B, 1, N]
        T_c_in_t:    [B, 1, M]
        T_air_sup_t: [B, 1, M]
        T_wat_sup_t: [B, 1, 1]
        fan_speed_t: [B, 1, M]
        """
        Batch = fan_speed_t.shape[0]
        eps = 1e-6

        # =========================
        # Effective IT heat
        # =========================
        eta_rack_eff = torch.clamp(self.eta_rack, min=0.9, max=1.0)
        self.Q_r = P_rack_t * 1e3  # [B, 1, N], W

        A_rack = torch.clamp(self.A_rack_, min=0.7, max=1.4)
        self.D_wat = torch.clamp(self.D_wat_, min=7e-3, max=10e-3)
        self.D_air = torch.clamp(self.D_air_, min=0.001, max=0.01)
        A_wat = torch.clamp(self.A_wat_, min=1.0, max=10.0)
        A_air = torch.clamp(self.A_air_, min=20.0, max=200.0)

        # =========================
        # Airflow coefficients
        # =========================
        air = self.airflow_coeff(fan_speed_t, P_rack_t, fan_speed_hist=fan_speed_hist, 
            power_rack_hist=power_rack_hist, T_r_in_hist=T_r_in_hist, T_air_sup_hist=T_air_sup_hist, T_wat_sup_hist=T_wat_sup_hist, V_wat_hist=V_wat_hist)

        alpha_s_in = air["alpha_s_in"]      # [B, N, M]
        alpha_r_in = air["alpha_r_in"]      # [B, N, N]
        alpha_s_ret = air["alpha_s_ret"]    # [B, M, M]
        alpha_r_ret = air["alpha_r_ret"]    # [B, M, N]

        self.m_rack = air["m_rack"]              # [B, 1, N], kg/s

        # =========================
        # RDHx heat removal
        # =========================
        self.v_air = self.m_rack / (self.rho_air * A_rack + eps)  # [B, 1, N]
        self.v_wat = V_wat_t / (torch.pi * self.D_wat ** 2 / 4) / self.N / 3600

        Re_air = self.Re_calculation(self.rho_air, self.v_air, self.D_air, self.mu_air)
        Re_wat = self.Re_calculation(self.rho_wat, self.v_wat, self.D_wat, self.mu_wat)

        f_air = self.fraction_factor(Re_air)
        f_wat = self.fraction_factor(Re_wat)

        Nu_air = self.Nu_calculation(f_air, self.Pr_air, Re_air, mode="air")
        Nu_wat = self.Nu_calculation(f_wat, self.Pr_wat, Re_wat, mode="wat")

        h_air = self.transfer_coef(self.k_air, Nu_air, self.D_air)
        h_wat = self.transfer_coef(self.k_wat, Nu_wat, self.D_wat)

        UA_inv = 1 / (h_air * A_air + eps) + 1 / (h_wat * A_wat + eps)
        self.UA = 1 / (UA_inv + eps)

        C_water = self.c_wat * self.rho_wat * V_wat_t / 3600 / self.N
        C_air = self.c_p * self.m_rack + eps

        self.C_min = torch.minimum(C_water, C_air)
        self.C_max = torch.maximum(C_water, C_air)
        self.R_c = self.C_min / (self.C_max + eps)
        self.NTU = self.UA / (self.C_min + eps)

        epsilon = self.heat_epsilon(self.R_c, self.NTU, C_air, C_water)
        self.epsilon = torch.clamp(epsilon, min=0.0, max=1.0)

        self.T_r_out_pre = T_r_in_t + self.Q_r / (self.m_rack * self.c_p + eps)

        self.deltaT = torch.maximum(
            self.T_r_out_pre - T_wat_sup_t,
            torch.zeros_like(self.T_r_out_pre),
        )

        self.Q_lqd = torch.minimum(
            self.epsilon * self.C_min * self.deltaT,
            self.Q_r,
        )  # [B, 1, N]

        Q_wat_tot = torch.sum(self.Q_lqd, dim=-1, keepdim=True) / 1e3  # [B, 1, 1], kW

        self.T_r_out = self.T_r_out_pre - self.Q_lqd / (self.m_rack * self.c_p + eps)

        # =========================
        # Build A and B according to your no-Tout formula
        # =========================
        T = torch.cat([T_r_in_t, T_c_in_t], dim=-1)  # [B, 1, N+M]

        Q_net = self.Q_r - self.Q_lqd  # [B, 1, N], W

        U = torch.cat(
            [
                T_air_sup_t,          # [B, 1, M]
                fan_speed_t / 100.0,  # [B, 1, M]
                Q_net,                # [B, 1, N]
            ],
            dim=-1,
        )  # [B, 1, 2M+N]

        fan_speed_norm = fan_speed_t / 100.0
        mask_fan = (fan_speed_norm.mean(dim=-1, keepdim=True) > 1e-6).float()

        alpha_s_in = alpha_s_in * mask_fan.view(Batch, 1, 1)
        alpha_r_in = alpha_r_in * mask_fan.view(Batch, 1, 1)
        alpha_s_ret = alpha_s_ret * mask_fan.view(Batch, 1, 1)
        alpha_r_ret = alpha_r_ret * mask_fan.view(Batch, 1, 1)

        self.A, self.B = self.build_AB_no_out(
            alpha_s_in=alpha_s_in,
            alpha_r_in=alpha_r_in,
            alpha_s_ret=alpha_s_ret,
            alpha_r_ret=alpha_r_ret,
            m_rack=self.m_rack,
            device=T_r_in_t.device,
            dtype=T_r_in_t.dtype,
        )

        # alpha 已经是 dot(m) * dt / m，所以这里不再乘 dt
        T_next = (
            T
            + torch.matmul(T, self.A.transpose(1, 2))
            + torch.matmul(U, self.B.transpose(1, 2))
        )

        T_r_next = T_next[..., :self.N]
        T_c_raw = T_next[..., self.N:]
        if getattr(self, "use_crac_hard_bound", False):
            T_c_next = torch.maximum(T_c_raw, T_air_sup_t)
        else:
            T_c_next = T_c_raw
        return T_r_next, T_c_next, Q_wat_tot, self.T_r_out, self.Q_lqd
    
    def forward(self, P_rack, V_wat, T_r_in, T_c_in, T_air_sup, T_wat_sup, fan_speed, fan_speed_hist, power_rack_hist, T_air_sup_hist, T_wat_sup_hist, V_wat_hist):
        """
        多步自回归预测

        Parameters
        ----------
        P_rack:
            [B, H, N]，未来 H 步 rack power。
        V_wat:
            [B, H, 1] 或 [B, 1, 1]，未来 H 步水流量；如果只有 1 步，则默认未来保持不变。
        T_r_in:
            [B, T, N]，历史 rack inlet temperature。
        T_c_in:
            [B, T, M]，历史 CRAC return-air temperature。
        T_air_sup:
            [B, H, M] 或 [B, 1, M]，未来 H 步 CRAC supply temperature。
        T_wat_sup:
            [B, H, 1] 或 [B, 1, 1]，未来 H 步水侧供水温度。
        fan_speed:
            [B, H, M] 或 [B, 1, M]，未来 H 步风机转速。
            
        fan_speed_hist:
            [B, T, M] 
        power_rack_hist:
            [B, T, N]

        Returns
        -------
        T_r_preds:
            [B, H, N]
        T_c_preds:
            [B, H, M]
        Q_wat_preds:
            [B, H, 1]
        """

        # --------------------------------------------------
        # 1. 预测步长 H
        # --------------------------------------------------
        H = P_rack.shape[1]

        # assert T_r_in.shape[1] == 1, "The shape of input data T_r_in is not 1, including historical series!"
        
        # --------------------------------------------------
        # 2. 历史长度 T 可以大于 1，但状态空间模型只取最后一步作为当前状态
        # --------------------------------------------------
        T_r_cur = T_r_in[:, -1:, :]   # [B, 1, N]
        T_c_cur = T_c_in[:, -1:, :]   # [B, 1, M]

        # --------------------------------------------------
        # 3. 用于保存多步预测结果
        # --------------------------------------------------
        T_r_preds = []
        T_c_preds = []
        Q_wat_preds = []

        # 可选：保存中间变量
        T_out_preds = []
        Q_lqd_preds = []

        # --------------------------------------------------
        # 4. 自回归 rollout
        # --------------------------------------------------
        fan_hist_cur = fan_speed_hist.clone()
        power_hist_cur = power_rack_hist.clone()
        T_r_in_cur = T_r_in.clone()
        
        T_air_sup_hist_cur = T_air_sup_hist.clone()
        T_wat_sup_hist_cur = T_wat_sup_hist.clone()
        V_wat_hist_cur = V_wat_hist.clone()
        
        for h in range(H):
    
            P_rack_h = P_rack[:, h:h+1, :]  # [B, 1, N]

            if V_wat.shape[1] == 1:
                V_wat_h = V_wat
            else:
                V_wat_h = V_wat[:, h:h+1, :]

            if T_air_sup.shape[1] == 1:
                T_air_sup_h = T_air_sup
            else:
                T_air_sup_h = T_air_sup[:, h:h+1, :]

            if T_wat_sup.shape[1] == 1:
                T_wat_sup_h = T_wat_sup
            else:
                T_wat_sup_h = T_wat_sup[:, h:h+1, :]

            if fan_speed.shape[1] == 1:
                fan_speed_h = fan_speed
            else:
                fan_speed_h = fan_speed[:, h:h+1, :]
                
            # =========================
            # 更新 GRU 历史窗口
            # =========================
            if h != 0:  # h = 0 的时候两个历史序列包含当前时刻的
                fan_hist_cur = torch.cat(
                    [fan_hist_cur[:, 1:, :], fan_speed_h],
                    dim=1
                )

                power_hist_cur = torch.cat(
                    [power_hist_cur[:, 1:, :], P_rack_h],
                    dim=1
                )
                
                T_r_in_cur = torch.cat(
                    [T_r_in_cur[:, 1:, :], T_r_cur],
                    dim=1
                )
                
                T_air_sup_hist_cur = torch.cat(
                    [T_air_sup_hist_cur[:, 1:, :], T_air_sup_h],
                    dim=1
                )
                
                T_wat_sup_hist_cur = torch.cat(
                    [T_wat_sup_hist_cur[:, 1:, :], T_wat_sup_h],
                    dim=1
                )
                
                V_wat_hist_cur = torch.cat(
                    [V_wat_hist_cur[:, 1:, :], V_wat_h],
                    dim=1
                )

            T_r_next, T_c_next, Q_wat_tot, T_r_out, Q_lqd = self.forward_one_step(
                P_rack_t=P_rack_h,
                V_wat_t=V_wat_h,
                T_r_in_t=T_r_cur,
                T_c_in_t=T_c_cur,
                T_air_sup_t=T_air_sup_h,
                T_wat_sup_t=T_wat_sup_h,
                fan_speed_t=fan_speed_h,
                
                fan_speed_hist=fan_hist_cur,
                power_rack_hist=power_hist_cur,
                T_r_in_hist = T_r_in_cur,
                
                T_air_sup_hist=T_air_sup_hist_cur,
                T_wat_sup_hist=T_wat_sup_hist_cur, 
                V_wat_hist=V_wat_hist_cur,
                
            )

            T_r_preds.append(T_r_next)
            T_c_preds.append(T_c_next)
            Q_wat_preds.append(Q_wat_tot)

            T_out_preds.append(T_r_out)
            Q_lqd_preds.append(Q_lqd)

            # 自回归更新状态
            T_r_cur = T_r_next
            T_c_cur = T_c_next
            
    

        # --------------------------------------------------
        # 5. 拼接为 [B, H, *]
        # --------------------------------------------------
        T_r_preds = torch.cat(T_r_preds, dim=1)      # [B, H, N]
        T_c_preds = torch.cat(T_c_preds, dim=1)      # [B, H, M]
        Q_wat_preds = torch.cat(Q_wat_preds, dim=1)  # [B, H, 1]

        self.T_out_preds = torch.cat(T_out_preds, dim=1)  # [B, H, N]
        Q_lqd_preds = torch.cat(Q_lqd_preds, dim=1)  # [B, H, N]

        return T_r_preds, T_c_preds, Q_wat_preds
