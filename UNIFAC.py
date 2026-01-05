import numpy as np
import matplotlib.pyplot as plt


# 2. Classe MoleculeUNIFAC
class MoleculeUNIFAC:
    """Classe pour définir une molécule en groupes UNIFAC"""

    def __init__(self, name, groups):
        """
        Paramètres :
        -----------
        name : str
            Nom de la molécule
        groups : dict
            Dictionnaire { nom_groupe : nombre d'occurrences }
        """
        self.name = name
        self.groups = groups

        # Paramètres de groupes UNIFAC (valeurs exemples)
        self.R = {
            'CH3': 0.9011, 'CH2': 0.6744, 'CH': 0.4469,
            'OH': 1.0000, 'H2O': 0.9200, 'CH3CO': 1.6724
        }

        self.Q = {
            'CH3': 0.848, 'CH2': 0.540, 'CH': 0.228,
            'OH': 1.200, 'H2O': 1.400, 'CH3CO': 1.488
        }

        # Calcul des paramètres moléculaires r et q
        self.r = sum(n * self.R[grp] for grp, n in groups.items())
        self.q = sum(n * self.Q[grp] for grp, n in groups.items())

    def __repr__(self):
        return (f"Molecule({self.name}): r={self.r:.4f}, q={self.q:.4f}, "
                f"groupes={self.groups}")


# 3. Fonction UNIFAC combinatoire
def unifac_combinatorial(x1, mol1, mol2):
    x2 = 1 - x1
    z = 10

    r1, r2 = mol1.r, mol2.r
    q1, q2 = mol1.q, mol2.q

    phi1 = x1 * r1 / (x1 * r1 + x2 * r2)
    phi2 = x2 * r2 / (x1 * r1 + x2 * r2)

    theta1 = x1 * q1 / (x1 * q1 + x2 * q2)
    theta2 = x2 * q2 / (x1 * q1 + x2 * q2)

    l1 = (z / 2) * (r1 - q1) - (r1 - 1)
    l2 = (z / 2) * (r2 - q2) - (r2 - 1)

    ln_gamma1 = (
        np.log(phi1 / x1)
        + (z / 2) * q1 * np.log(theta1 / phi1)
        + l1
        - (phi1 / x1) * (x1 * l1 + x2 * l2)
    )

    ln_gamma2 = (
        np.log(phi2 / x2)
        + (z / 2) * q2 * np.log(theta2 / phi2)
        + l2
        - (phi2 / x2) * (x1 * l1 + x2 * l2)
    )

    return ln_gamma1, ln_gamma2


# 4. Définition des molécules
ethanol = MoleculeUNIFAC('Ethanol', {'CH3': 1, 'CH2': 1, 'OH': 1})
eau = MoleculeUNIFAC('Eau', {'H2O': 1})
acetone = MoleculeUNIFAC('Acetone', {'CH3': 2, 'CH3CO': 1})

print(ethanol)
print(eau)
print(acetone)

# 5. Calcul
x1_range = np.linspace(0.01, 0.99, 99)
ln_g1, ln_g2 = unifac_combinatorial(x1_range, ethanol, eau)

gamma1 = np.exp(ln_g1)
gamma2 = np.exp(ln_g2)

# 6. Graphique
plt.figure(figsize=(8, 5))
plt.plot(x1_range, gamma1, label="Ethanol")
plt.plot(x1_range, gamma2, label="Eau")
plt.axhline(1, linestyle="--")
plt.xlabel("Fraction molaire d'éthanol")
plt.ylabel("Coefficient d'activité (partie combinatoire)")
plt.legend()
plt.grid()
plt.show()