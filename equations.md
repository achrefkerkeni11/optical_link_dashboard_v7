# Équations utilisées

## Puissance en dBm

P(dBm) = 10 log10(P(mW))

## Atténuation linéique

alpha = -(10/L) log10(P(L)/P(0))

P(L) = P(0) 10^(-alpha L / 10)

En dBm :

P(L)dBm = P(0)dBm - alpha L

## Bilan de liaison

Afixes = Nc Ac + Ne Ae + Aautres

Pr(L) = Pe - alpha L - Afixes

## Seuil minimal

Pmin = Srx + M

La condition de puissance est :

Pr(L) >= Pmin

## Distance maximale par puissance

Lmax_power = (Pe - Afixes - Srx - M) / alpha

## Rétrodiffusion / OTDR

La trace présente une pente liée à l'atténuation et des escaliers liés aux connecteurs, épissures et discontinuités. Les pics représentent des réflexions indicatives.

## Dispersion

t_chrom/km = |D| Delta_lambda

t_disp/km = sqrt(t_chrom/km^2 + t_modal/km^2)

t_disp(L) = t_disp/km L

## Débit maximal

Rb_max(Mbit/s) ≈ 700 / t_disp(ns)
