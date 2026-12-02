import numpy as np, json, sys
sys.argv=['x']
exec(open('analisis_informe.py', encoding='utf-8').read().split('# ================================================================ FIGURAS')[0].replace('json.dump(R, open("resultados.json", "w"), indent=1, default=float)',''))
X={}
for dl in [0.77, DELTA-U_DELTA, DELTA, DELTA+U_DELTA]:
    X[f'HA_d{dl:.2f}']=ajuste_conc('2ahora',dl)['H']; X[f'HB300_d{dl:.2f}']=ajuste_conc('3ahora',dl,300)['H']
e=E['3ahora']; m=e['t']>=300; t=e['t'][m]-300; y=e['Tm'][m]; Ti=e['Ta'][m]
r=least_squares(lambda p: concentrado(t,Ti+p[2],p[0],p[1])-y,[y[0],800,1.0]); X['B300_delta_libre']=(r.x[2],C/r.x[1])
for n in E:
  for dl in [0,DELTA]:
    lst=[]
    for a,b in [(300,900),(900,1500),(1500,1860)]:
        mm=(E[n]['t']>=a)&(E[n]['t']<b); t=E[n]['t'][mm]-a; y=E[n]['Tm'][mm]; Ti=E[n]['Ta'][mm]+dl
        r=least_squares(lambda p: concentrado(t,Ti,p[0],p[1])-y,[y[0],800]); lst.append((round(float((y-Ti).mean()),2),round(C/r.x[1],4)))
    X[f'vent300_{n}_{dl:.2f}']=lst
# factores de autocorrelacion para extension
def fac(res):
    res=res-res.mean(); ac=np.correlate(res,res,'full')[len(res)-1:]/np.sum(res**2)
    k=np.argmax(ac<0); return 1+2*ac[1:k].sum()
for lab in ['sin','con']:
    xa=EXT[lab]['A']; e=E['2ahora']
    res=extension(e['t'],e['Ta']+(0 if lab=='sin' else DELTA),xa['T0'][0],xa['H0'],xa['beta'])-e['Tm']
    f=fac(res); X[f'ext_{lab}_fac']=f; X[f'ext_{lab}_ubeta_corr']=xa['ubeta']*np.sqrt(f); X[f'ext_{lab}_uH0_corr']=xa['uH0']*np.sqrt(f)
    xab=EXT[lab]['AB']; X[f'extAB_{lab}']=(xab['H0'],xab['beta'],xab['corr'])
X['fac_conc_A']=fac(AJ['sin']['A']['res'])
# convección natural (Churchill-Chu, cilindro horizontal) y radiación
nu,ka,Pr,g=15.89e-6,0.0263,0.707,9.8
D=None
# D implícito: pi D L + pi D^2/2 = A_S
from scipy.optimize import brentq
D=CFG.BARRA['diametro_m']; X['D_mm']=D*1e3
X['m_geom_D']=RHO*np.pi*D**2/4*L; X['U_C_REL']=U_C_REL; X['A_S']=A_S
for dT in [2,5,10,20,30]:
    Tf=298+dT/2; Ra=g*(1/Tf)*dT*D**3/nu**2*Pr
    Nu=(0.60+0.387*Ra**(1/6)/(1+(0.559/Pr)**(9/16))**(8/27))**2
    X[f'hnat_{dT}']=(round(Ra,1),round(Nu*ka/D,2))
X['hrad_eps1']=4*5.67e-8*(298+5)**3
for v in [0.05,0.1,0.2,0.5]:
    Re=v*D/nu
    Cc,mm=(0.911,0.385) if Re<40 else (0.683,0.466)
    X[f'hforz_{v}']=(round(Re,1),round(Cc*Re**mm*Pr**(1/3)*ka/D,1))
X['h_eff']={k:R[k]['H_A']/A_S for k in ['conc_sin','conc_con']}
X['h_eff_conj']=R['conjunto_con_B300'][0]/A_S
X['Bi']=(R['conc_con']['H_A']/A_S)*(D/4)/K
X['Gr10']=g/303*10*D**3/nu**2
json.dump(X,open('extra.json','w'),indent=1,default=float); print(json.dumps(X,indent=1,default=float))

# ---- ventanas de 5 min contadas desde el máximo de temperatura (incluye A antes de la marca)
VP = {}
for n in ['2ahora', '3ahora']:
    d = E[n]['full']; tm = d['T'].mean(1); jp = int(np.argmax(suav(tm, 31))); tp = d['t'][jp]
    fin = E[n]['t_marca'] + (T_CORTE[n] if T_CORTE[n] else 1e9)
    lst = []
    for a in np.arange(60, 4000, 300):
        m = (d['t'] >= tp + a) & (d['t'] < tp + a + 300) & (d['t'] < fin)
        if m.sum() < 290: break
        t = d['t'][m] - d['t'][m][0]; y = tm[m]
        for dl in [0.0, DELTA]:
            Ti = d['Ta'][m] + dl
            r = least_squares(lambda p: concentrado(t, Ti, p[0], p[1]) - y, [y[0], 600])
            cov = np.linalg.inv(r.jac.T @ r.jac) * np.sum(r.fun**2) / (len(y) - 2)
            uH = C / r.x[1]**2 * np.sqrt(cov[1, 1] * fac(r.fun))     # corregida por autocorrelación
            lst.append(dict(t_desde_max=float(a + 150), t_desde_marca=float(tp + a + 150 - E[n]['t_marca']), delta=dl,
                            theta=float((y - Ti).mean()), H=float(C / r.x[1]), uH=float(uH)))
    VP[n] = dict(t_max=float(tp), t_max_rel_marca=float(tp - E[n]['t_marca']), T_max=float(suav(tm, 31)[jp]), v=lst)
json.dump(VP, open('ventanas_desde_maximo.json', 'w'), indent=1)
for n in VP:
    print(n, 'max en t =', VP[n]['t_max_rel_marca'], 's respecto de la marca')
    for v in VP[n]['v']:
        if v['delta'] > 0: print(f"   {v['t_desde_max']:6.0f} s tras el max ({v['t_desde_marca']:6.0f} s marca)  theta={v['theta']:5.2f}  H={v['H']:.4f}")
fig, ax = plt.subplots(figsize=(3.6, 2.6))
for n, c, nom in [('2ahora', COL[0], 'A'), ('3ahora', COL[1], 'B')]:
    v = [x for x in VP[n]['v'] if x['delta'] > 0 and x['theta'] > 2]
    pre = [x for x in v if x['t_desde_marca'] < 0]; pos = [x for x in v if x['t_desde_marca'] >= 0]
    ax.errorbar([x['theta'] for x in pos], [x['H'] for x in pos], yerr=[x['uH'] for x in pos], fmt='o-', color=c, ms=4, capsize=2, label=f'{nom}, después de la marca')
    if pre: ax.errorbar([x['theta'] for x in pre], [x['H'] for x in pre], yerr=[x['uH'] for x in pre], fmt='s', color=c, mfc='white', ms=4, capsize=2, label=f'{nom}, antes de la marca')
ax.set_xlabel('exceso medio corregido, θ − δ [K]'); ax.set_ylabel('H [W/K]'); ax.legend(fontsize=6)
ax.set_title('ventanas de 5 min desde el máximo (θ − δ > 2 K)', fontsize=8)
fig.savefig('figuras/f6_ventanas_desde_maximo.pdf', bbox_inches='tight')

# ---- ensayo A completo desde el máximo: H constante y extensión, con y sin delta; predicción de B
DM = {}
d = E['2ahora']['full']; tm = d['T'].mean(1); jp = int(np.argmax(suav(tm, 31)))
for off in [60, 300]:
    m = (d['t'] >= d['t'][jp] + off) & (d['t'] < E['2ahora']['t_marca'] + T_CORTE['2ahora']); t = d['t'][m] - d['t'][m][0]; y = tm[m]
    for dl in [0.0, DELTA]:
        Ti = d['Ta'][m] + dl
        r = least_squares(lambda p: concentrado(t, Ti, p[0], p[1]) - y, [y[0], 700]); H = C / r.x[1]
        b = E['3ahora']; e1 = concentrado(b['t'], b['Ta'] + dl, b['Tm'][0], C / H) - b['Tm']
        rx = least_squares(lambda p: extension(t, Ti, p[2], p[0], p[1]) - y, [0.1, 0.01, y[0]])
        res = rx.fun - rx.fun.mean(); ac = np.correlate(res, res, 'full')[len(res) - 1:] / np.sum(res**2); k = np.argmax(ac < 0); f = 1 + 2 * ac[1:k].sum()
        cov = np.linalg.inv(rx.jac.T @ rx.jac) * np.sum(rx.fun**2) / (len(y) - 3) * f
        e2 = extension(b['t'], b['Ta'] + dl, b['Tm'][0], rx.x[0], rx.x[1]) - b['Tm']
        DM[f'{off}_{dl:.2f}'] = dict(theta0=float(y[0] - Ti[0]), H=float(H), rms=float(np.sqrt(np.mean(r.fun**2))),
            predB_rms=float(np.sqrt(np.mean(e1**2))), predB_sesgo=float(e1.mean()),
            H0=float(rx.x[0]), beta=float(rx.x[1]), u_beta=float(np.sqrt(cov[1, 1])), corr=float(cov[0, 1] / np.sqrt(cov[0, 0] * cov[1, 1])),
            rms_ext=float(np.sqrt(np.mean(rx.fun**2))), predB_ext_rms=float(np.sqrt(np.mean(e2**2))), predB_ext_sesgo=float(e2.mean()))
json.dump(DM, open('A_desde_maximo.json', 'w'), indent=1)
print(json.dumps(DM, indent=1))
