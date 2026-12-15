"""
    CRN class for CRNSim.
"""

import re
from math import factorial, comb
import numpy as np
import sympy as sp
from scipy.sparse import lil_matrix

from .moments import _moment_symbol, _normal_order_product

# Matches one term of a complex string, e.g. '2A' or "B'". The first
# group is the optional coefficient, the second the species name.
_COEF_SPECIES = re.compile(r"^(\d*)([A-Za-z_][A-Za-z0-9_']*)$")

def _eqs_to_system(eqs):
    """
    Concatenate a list of scalar sympy equations into a single matrix
    equation  LHS = RHS,  where LHS and RHS are column matrices of the
    individual left- and right-hand sides.

    Parameters
    ----------
    eqs : list of sympy.Eq
        The scalar equations to concatenate.

    Returns
    -------
    sympy.Eq
        A single matrix equation LHS = RHS.
    """
    lhs = sp.Matrix([eq.lhs for eq in eqs])
    rhs = sp.Matrix([eq.rhs for eq in eqs])
    return sp.Eq(lhs, rhs)

def _enumerate_bounded_simplex(M, N):
    """
    Enumerate all tuples of M non-negative integers with sum <= N.

    Parameters
    ----------
    M : int
        Number of entries in each tuple.
    N : int
        Maximum sum of the entries.

    Returns
    -------
    list of tuple of int
        All tuples (n_1, ..., n_M) with n_i >= 0 and sum(n_i) <= N,
        ordered by increasing total sum.
    """
    out = []
    # Recursively build tuples of length M by choosing the value of each
    # entry in turn. The last entry is fixed by the constraint that the
    # total sum equals the target value d.
    def rec(remaining, cur, depth):
        # Base case: the last entry gets whatever is left
        if depth == M - 1:
            out.append(tuple(cur + [remaining]))
            return
        # Recursive case: choose the value of entry "depth", then recurse
        # with the remaining budget
        for i in range(remaining + 1):
            rec(remaining - i, cur + [i], depth + 1)
    # Enumerate across all target total sums
    for d in range(N + 1):
        rec(d, [], 0)
    return out


class CRN:
    """
    Chemical reaction network.

    A CRN is a set of species together with a list of reactions, each
    specified as a reactant complex, a product complex, and a rate
    constant. On construction, the network enumerates all complexes up
    to the maximum order appearing in the reactions, and exposes the
    matrices, vectors, and symbolic operators that describe its
    mean-field, CME, and adjoint formulations.
    """

    # INITIALIZATION
    def __init__(self, species, reactions):
        """
        Parse a list of species and reactions, and build the complex
        structure of the network.

        Parameters
        ----------
        species : list of str
            Species names, e.g. ["A", "B"].
        reactions : list of (str, str, float)
            Each entry is (reactant, product, rate), where reactant and
            product are complex strings (e.g. "2A + B") and rate is the
            microscopic rate constant.
        """
        self.species = list(species)
        self.M = len(self.species)
        self.species_index = {s: i for i, s in enumerate(self.species)}
        self.s = len(reactions)

        # Largest complex order among reactants and products
        p = 1
        for r, p_str, _ in reactions:
            p = max(p, self._complex_order(r), self._complex_order(p_str))

        # Enumerate all complexes up to order p
        self.complex_vectors = self._enumerate_complexes(p)
        self.complexes = [self._format_complex(v) for v in self.complex_vectors]
        self.Q = len(self.complexes)
        self.complex_index = {c: i for i, c in enumerate(self.complexes)}

        # Map each user reaction to complex indices and collect its rate
        self.reactions = []
        rates = []
        for r, p_str, rate in reactions:
            i_r = self.complex_index[self._canonical_name(r)]
            i_p = self.complex_index[self._canonical_name(p_str)]
            self.reactions.append((i_r, i_p, len(rates)))
            rates.append(float(rate))
        self.constants = np.asarray(rates, dtype=float)

    # PARSING AND FORMATTING HELPERS
    def _parse_complex(self, c):
        """
        Parse a complex string into the integer species vector.

        Parameters
        ----------
        c : str
            The complex string, e.g. '2A + B'.

        Returns
        -------
        ndarray of int, shape (M,)
            The species counts in the complex, e.g. [2, 1, 0, ...].
        """
        v = np.zeros(self.M, dtype=int)
        for term in c.replace("+", "*").split("*"):
            term = term.strip()
            if not term:
                continue
            # Special case: '0' is the empty complex
            if term == "0":
                continue
            m = _COEF_SPECIES.match(term)
            if m is None:
                raise ValueError(f"cannot parse term {term!r} in complex {c!r}")
            coef = int(m.group(1)) if m.group(1) else 1
            name = m.group(2)
            if name not in self.species_index:
                raise ValueError(f"unknown species {name!r} in complex {c!r}")
            v[self.species_index[name]] += coef
        return v

    def _format_complex(self, v):
        """
        Inverse of _parse_complex: integer vector -> complex string.

        Parameters
        ----------
        v : array_like of int, shape (M,)
            The species counts in the complex.

        Returns
        -------
        str
            The complex string, e.g. [2, 1, 0, ...] -> '2A + B'.
        """
        parts = []
        for a, count in enumerate(v):
            if count == 0:
                continue
            parts.append(self.species[a] if count == 1 else f"{count}{self.species[a]}")
        return " + ".join(parts) if parts else "0"

    def _canonical_name(self, c):
        """
        Normalise a complex string so that equivalent orderings agree.

        Parameters
        ----------
        c : str
            The complex string, e.g. 'A + B' or 'B + A'.

        Returns
        -------
        str
            The canonical form, e.g. 'A + B'.
        """
        return self._format_complex(self._parse_complex(c))

    def _complex_order(self, c):
        """
        Total number of particles in a complex string.

        Parameters
        ----------
        c : str
            The complex string.

        Returns
        -------
        int
            The sum of the species counts in the complex.
        """
        return int(np.sum(self._parse_complex(c)))

    # COMPLEX ENUMERATION
    def _enumerate_complexes(self, p):
        """
        All complexes of total order at most p.

        Parameters
        ----------
        p : int
            Maximum total order.

        Returns
        -------
        list of ndarray of int
            All integer vectors in Z_{>=0}^M with sum <= p.
        """
        return [np.array(v, dtype=int)
                for v in _enumerate_bounded_simplex(self.M, p)]

    # SYMBOLIC RATE LOOKUP
    def _get_rate(self, k_idx, symbolic_rates):
        """
        Return a rate constant, either as a symbolic z{k_idx} or as an
        exact rational derived from the user-supplied decimal literal.

        Parameters
        ----------
        k_idx : int
            Index of the reaction whose rate is requested.
        symbolic_rates : bool
            If True, return a symbolic symbol z{k_idx}; if False, return
            an exact rational (sp.nsimplify recovers e.g. 0.016 -> 2/125).

        Returns
        -------
        sympy.Symbol or sympy.Rational
            The rate constant.
        """
        if symbolic_rates:
            return sp.Symbol(f"z{k_idx}")
        return sp.nsimplify(self.constants[k_idx], rational=True)

    # CRN MATRICES AND VECTORS
    def QMatrix(self):
        """
        Complex stoichiometry matrix Q of size (# species x # complexes).

        Q_{i,j} is the number of units of species i in complex j.

        Returns
        -------
        ndarray of int, shape (M, Q)
            The matrix Q.
        """
        return np.array(self.complex_vectors).T

    def KMatrix(self):
        """
        Kirchhoff matrix K of size (# complexes x # complexes).

        K_{i,j} = k_{i,j} for the reaction (q_i, q_j),
        K_{i,i} = -sum_j k_{i,j}.

        Returns
        -------
        ndarray of float, shape (Q, Q)
            The matrix K.
        """
        K = np.zeros((self.Q, self.Q))
        for (i_r, i_p, k_idx) in self.reactions:
            rate = self.constants[k_idx]
            K[i_p, i_r] += rate
            K[i_r, i_r] -= rate
        return K

    def CMatrix(self):
        """
        Coefficient matrix C = Q K of size (# species x # complexes).

        Column j is the net species change caused by complex j, weighted
        by the sum of rates of reactions leaving complex j.

        Returns
        -------
        ndarray of float, shape (M, Q)
            The matrix C.
        """
        return self.QMatrix() @ self.KMatrix()

    def DeltaMatrix(self):
        """
        Reaction stoichiometry matrix Q^(Delta) of size
        (# species x # reactions).

        Column j is the net species change of reaction j.

        Returns
        -------
        ndarray of int, shape (M, s)
            The matrix Q^(Delta).
        """
        Qd = np.zeros((self.M, self.s))
        for j, (i_r, i_p, _) in enumerate(self.reactions):
            Qd[:, j] = self.complex_vectors[i_p] - self.complex_vectors[i_r]
        return Qd

    def WMatrix(self):
        """
        Rate constant matrix W of size (# reactions x # complexes).

        W_{j,i} = k_j if complex i is the reactant of reaction j, and 0
        otherwise.

        Returns
        -------
        ndarray of float, shape (s, Q)
            The matrix W.
        """
        W = np.zeros((self.s, self.Q))
        for j, (i_r, i_p, k_idx) in enumerate(self.reactions):
            W[j, i_r] = self.constants[k_idx]
        return W

    def DictionaryVector(self, x):
        """
        Mass-action monomial dictionary d(x) of size (# complexes x 1).

        Entry j is prod_i x_i^{Q_{i,j}}.

        Parameters
        ----------
        x : array_like, shape (M,)
            The concentration vector at which to evaluate d.

        Returns
        -------
        ndarray of float, shape (Q,)
            The vector d(x).
        """
        Q_mat = self.QMatrix()
        d = np.ones(self.Q)
        for i in range(self.Q):
            for a in range(self.M):
                if Q_mat[a, i] > 0:
                    d[i] *= x[a] ** Q_mat[a, i]
        return d

    def RatesVector(self, x):
        """
        Mass-action reaction-rate vector v(x) of size (# reactions x 1).

        Entry j is the mass-action rate of reaction j at concentration x.

        Parameters
        ----------
        x : array_like, shape (M,)
            The concentration vector at which to evaluate v.

        Returns
        -------
        ndarray of float, shape (s,)
            The vector v(x).
        """
        v = np.zeros(self.s)
        for j, (i_r, i_p, k_idx) in enumerate(self.reactions):
            qr = self.complex_vectors[i_r]
            h = 1.0
            for a in range(self.M):
                if qr[a] > 0:
                    h *= x[a] ** qr[a]
            v[j] = self.constants[k_idx] * h
        return v

    # MACROSCOPIC (THERMODYNAMIC-LIMIT) MEAN FIELD
    def macroscopic_rate_constants(self, N):
        """
        Macroscopic rate constants rho'_{ij} = z_{ij} N^{Ord(q_i) - 1} /
        prod_w Q_{w,i}!, where Ord(q_i) = sum_w Q_{w,i} is the order of 
        the reactant complex q_i.

        These are the rate constants that appear in the law of mass
        action in concentration variables y = n / N (see Sec. 5.5.1 of
        the paper).

        Parameters
        ----------
        N : int or sympy.Symbol
            System size (number of particles). May be symbolic.

        Returns
        -------
        ndarray of float or sympy expression, shape (s,)
            The macroscopic rate constants. Floats if N is numeric,
            sympy expressions otherwise.
        """
        rho_prime = np.empty(self.s, dtype=object)
        for j, (i_r, i_p, k_idx) in enumerate(self.reactions):
            qr = self.complex_vectors[i_r]
            k_i = int(qr.sum())
            factorial_prod = 1
            for a in range(self.M):
                factorial_prod *= factorial(int(qr[a]))
            rho_prime[j] = sp.Rational(self.constants[k_idx]) * N**(k_i - 1) / factorial_prod
        # If N is numeric, all entries are plain numbers: return floats
        if all(not isinstance(x, sp.Basic) for x in rho_prime):
            return np.asarray(rho_prime, dtype=float)
        return rho_prime

    def macroscopic_rates(self, y, N):
        """
        Law-of-mass-action rate vector v(y) in concentration variables.

        Entry j is rho'_j * prod_w y_w^{Q_{w,i_j}}.

        Parameters
        ----------
        y : array_like, shape (M,)
            Concentrations y_w = n_w / N.
        N : int or sympy.Symbol
            System size used to scale the rate constants.

        Returns
        -------
        ndarray of float or sympy expression, shape (s,)
            The reaction rates at y.
        """
        rho_prime = self.macroscopic_rate_constants(N)
        v = np.zeros(self.s, dtype=type(rho_prime[0]))
        for j, (i_r, i_p, k_idx) in enumerate(self.reactions):
            qr = self.complex_vectors[i_r]
            h = 1
            for a in range(self.M):
                if qr[a] > 0:
                    h = h * y[a] ** int(qr[a])
            v[j] = rho_prime[j] * h
        return v

    def meanfield_rhs(self, y, N):
        """
        Macroscopic rate equations dy/dt = Q^Delta v(y), with
        concentrations y = n/N and law-of-mass-action rates v(y)
        (scaled constants rho').

        Parameters
        ----------
        y : array_like, shape (M,)
            Concentrations y_w = n_w / N.
        N : int or sympy.Symbol
            System size used to scale the microscopic rate constants.

        Returns
        -------
        ndarray
            The vector dy/dt at y.
        """
        return self.DeltaMatrix() @ self.macroscopic_rates(y, N)

    def mf_ode_sym(self, N=None, symbolic_rates=True):
        """
        Macroscopic mean-field ODE system as a sympy expression.

        Parameters
        ----------
        N : int, sympy.Symbol, or None
            System size. If None, N is treated as a symbolic parameter,
            showing the scaling explicitly.
        symbolic_rates : bool
            If True, use symbols z0, z1, ... for the microscopic rates.
            If False, substitute exact rationals.

        Returns
        -------
        sympy.Eq
            A single matrix equation d y / d t = f(y).
        """
        y_sym = sp.symbols(" ".join(f"y_{name}" for name in self.species), positive=True)
        # sp.symbols returns a single Symbol when there is only one species;
        # force a tuple so we can always index by species
        if not isinstance(y_sym, tuple):
            y_sym = (y_sym,)

        if N is None:
            N_sym = sp.Symbol("N", positive=True, integer=True)
        elif isinstance(N, sp.Basic):
            N_sym = N
        else:
            N_sym = sp.Integer(N)

        # Macroscopic rate constants, one per reaction
        rho_prime = {}
        for j, (i_r, i_p, k_idx) in enumerate(self.reactions):
            qr = self.complex_vectors[i_r]
            k_i = int(qr.sum())
            fprod = 1
            for a in range(self.M):
                fprod *= factorial(int(qr[a]))
            z = self._get_rate(k_idx, symbolic_rates)
            rho_prime[j] = sp.simplify(z * N_sym**(k_i - 1) / fprod)

        # Build the RHS of each species
        rhs = [sp.Integer(0)] * self.M
        for j, (i_r, i_p, k_idx) in enumerate(self.reactions):
            qr = self.complex_vectors[i_r]
            qp = self.complex_vectors[i_p]
            # Mass-action monomial in y
            monomial = sp.Integer(1)
            for a in range(self.M):
                if qr[a] > 0:
                    monomial *= y_sym[a] ** int(qr[a])
            v_j = rho_prime[j] * monomial
            for a in range(self.M):
                shift = int(qp[a]) - int(qr[a])
                if shift != 0:
                    rhs[a] += shift * v_j

        eqs = [sp.Eq(sp.Derivative(y_sym[a], sp.Symbol("t")), sp.simplify(rhs[a]))
               for a in range(self.M)]
        return _eqs_to_system(eqs)

    # SYMBOLIC OPERATOR
    def reactions_to_operator(self, symbolic_rates=True):
        """
        Symbolic forward operator G and its adjoint G^dagger.

        Uses
            G_{i->j}     = (z_{ij} / prod Q_{omega,i}!) * P_i * (X_j - X_i)
            G^dag_{i->j} = (z_{ij} / prod Q_{omega,i}!) * (X_j^dag - X_i^dag) * P_i^dag
        with P_i = prod p_omega^{Q_{omega,i}} and X_i = prod x_omega^{Q_{omega,i}}.

        Parameters
        ----------
        symbolic_rates : bool
            If True, use symbols z0, z1, ... for the microscopic rates.
            If False, substitute exact rationals.

        Returns
        -------
        (G, G_dagger) : (sympy.Expr, sympy.Expr)
            The forward operator G and its adjoint G^dagger, as sympy
            expressions in the non-commutative symbols p, x, p_dag, x_dag.
        """
        p_sym  = [sp.Symbol(f"p_{self.species[i]}", commutative=False) for i in range(self.M)]
        x_sym  = [sp.Symbol(f"x_{self.species[i]}", commutative=False) for i in range(self.M)]
        pd_sym = [sp.Symbol(f"p_dag_{self.species[i]}", commutative=False) for i in range(self.M)]
        xd_sym = [sp.Symbol(f"x_dag_{self.species[i]}", commutative=False) for i in range(self.M)]

        G_terms = []
        Gdag_terms = []
        for (i_r, i_p, k_idx) in self.reactions:
            z = self._get_rate(k_idx, symbolic_rates)
            qr = self.complex_vectors[i_r]
            qp = self.complex_vectors[i_p]

            # Normalisation factor 1 / prod_w Q_{w,i}!
            norm = sp.Integer(1)
            for a in range(self.M):
                if qr[a] > 0:
                    norm /= sp.factorial(int(qr[a]))

            # P_i, X_i, X_j, Pd_i, Xd_i, Xd_j
            P_i = sp.Integer(1)
            X_i = sp.Integer(1)
            X_j = sp.Integer(1)
            Pd_i = sp.Integer(1)
            Xd_i = sp.Integer(1)
            Xd_j = sp.Integer(1)
            for a in range(self.M):
                if qr[a] > 0:
                    P_i  *= p_sym[a] ** int(qr[a])
                    X_i  *= x_sym[a] ** int(qr[a])
                    Pd_i *= pd_sym[a] ** int(qr[a])
                    Xd_i *= xd_sym[a] ** int(qr[a])
                if qp[a] > 0:
                    X_j  *= x_sym[a] ** int(qp[a])
                    Xd_j *= xd_sym[a] ** int(qp[a])

            G_terms.append(z * norm * P_i * (X_j - X_i))
            Gdag_terms.append(z * norm * (Xd_j - Xd_i) * Pd_i)

        return sum(G_terms, sp.Integer(0)), sum(Gdag_terms, sp.Integer(0))

    # SYMBOLIC RULES
    def reactions_to_rules(self, i_r, i_p, k_idx, symbolic_rates=True):
        """
        Symbolic contribution of one reaction to the CME, in terms of
        binomials of a generic state n.

        Parameters
        ----------
        i_r : int
            Index of the reactant complex.
        i_p : int
            Index of the product complex.
        k_idx : int
            Index of the reaction, used to look up its rate constant.
        symbolic_rates : bool
            If True, use a symbol z{k_idx} for the rate; if False, use
            an exact rational.

        Returns
        -------
        dict
            {(shift, sign): coefficient} where shift is q_j - q_i, sign
            is +1 for the off-diagonal (gain) term and -1 for the
            diagonal (loss) term.
        """
        n_sym = [sp.Symbol(f"n_{self.species[a]}", positive=True, integer=True)
                 for a in range(self.M)]
        z = self._get_rate(k_idx, symbolic_rates)
        qr = self.complex_vectors[i_r]
        qp = self.complex_vectors[i_p]
        shift = tuple(int(qp[a]) - int(qr[a]) for a in range(self.M))

        # h_i(n) = prod_omega binom(n_omega, Q_omega_i)
        h_i = sp.Integer(1)
        for a in range(self.M):
            if qr[a] > 0:
                h_i *= sp.binomial(n_sym[a], int(qr[a]))

        return {
            (shift, +1): z * h_i,
            ((0,) * self.M, -1): z * h_i,
        }

    # PRINT THE CME
    def cme_sym(self, adjoint=False, symbolic_rates=True):
        """
        Generic CME (or its adjoint) as a sympy equation.

        Parameters
        ----------
        adjoint : bool
            If True, return the adjoint (backward) equation for a test
            function Phi; if False, the forward CME for the state Psi.
        symbolic_rates : bool
            If True, use symbols z0, z1, ... for the microscopic rates.
            If False, substitute exact rationals.

        Returns
        -------
        sympy.Eq
            The CME as a single equation.
        """
        # n symbols and the state function (Unicode Greek so sympy's
        # LaTeX printer emits \Psi / \Phi rather than P-s-i / P-h-i)
        n_sym = [sp.Symbol(f"n_{self.species[a]}", positive=True, integer=True)
                 for a in range(self.M)]
        fname = "Φ" if adjoint else "Ψ"
        psi = sp.Function(fname)

        total = sp.Integer(0)

        for (i_r, i_p, k_idx) in self.reactions:
            rules = self.reactions_to_rules(i_r, i_p, k_idx, symbolic_rates)
            for (shift, sign), coef in rules.items():
                if adjoint:
                    # Backward: Phi(n + shift) - Phi(n), coefficient at n
                    src = tuple(n_sym[a] + shift[a] for a in range(self.M))
                    total += sign * coef * psi(*src)
                else:
                    # Forward
                    if sign == +1:
                        # Gain: coef at (n - shift), source (n - shift)
                        sub = {n_sym[a]: n_sym[a] - shift[a] for a in range(self.M)}
                        coef_shifted = coef.subs(sub)
                        src = tuple(n_sym[a] - shift[a] for a in range(self.M))
                        total += coef_shifted * psi(*src)
                    else:
                        # Loss: -coef at n, source n
                        total += sign * coef * psi(*n_sym)

        # LHS: a plain symbol with a LaTeX rendering of dot notation,
        # so Jupyter shows \dot{\Psi} / \dot{\Phi} instead of dPsi/dt
        lhs = sp.Symbol(
            f"d{fname}/dt",
            latex=r"\dot{\Phi}" if adjoint else r"\dot{\Psi}",
        )

        return sp.Eq(lhs, total)

    # NUMERIC SPARSE MATRIX AND LATTICE
    def build_G(self, N_total):
        """
        Sparse forward generator G on the Fock lattice F_{<= N_total}.

        Follows the convention G_{m,n} = r_{ij}(n) for m = n + Delta,
        meaning row index = target, column index = source.

        Parameters
        ----------
        N_total : int
            Total particle number truncation of the lattice.

        Returns
        -------
        (G, states, state_index) : (scipy.sparse.csr_matrix, list, dict)
            G is the forward generator; states is the ordered list of
            lattice states; state_index maps each state tuple to its
            index in states.
        """
        states = list(self._enumerate_fock_states(N_total))
        state_index = {s: i for i, s in enumerate(states)}
        n = len(states)
        G = lil_matrix((n, n))

        for i, state in enumerate(states):
            for (i_r, i_p, k_idx) in self.reactions:
                qr = self.complex_vectors[i_r]
                qp = self.complex_vectors[i_p]
                z = self.constants[k_idx]

                # h_i(n) = prod binom(n_omega, Q_omega_i).
                # If the current state has fewer particles of some species
                # than the reactant complex requires, the reaction cannot
                # fire from this state.
                h = 1.0
                valid = True
                for a in range(self.M):
                    if qr[a] > 0:
                        if state[a] < qr[a]:
                            valid = False
                            break
                        h *= comb(state[a], int(qr[a]))
                if not valid:
                    continue

                prop = z * h
                shift = tuple(int(qp[a]) - int(qr[a]) for a in range(self.M))
                target = tuple(state[a] + shift[a] for a in range(self.M))

                # Loss: G[n, n] = -sum(prop)
                G[i, i] -= prop

                # Gain: G[m, n] = prop.
                # If the target falls outside the truncated lattice, the
                # probability leaks out (this is the FSP truncation).
                if target in state_index:
                    j = state_index[target]
                    G[j, i] += prop

        return G.tocsr(), states, state_index

    def _enumerate_fock_states(self, N):
        """
        Enumerate all lattice states in F_{<= N} for this CRN.

        Parameters
        ----------
        N : int
            Total particle number truncation of the lattice.

        Returns
        -------
        list of tuple
            All state tuples (n_1, ..., n_M) with sum <= N, ordered by
            increasing total particle number.
        """
        return _enumerate_bounded_simplex(self.M, N)

    # MESOSCOPIC MOMENT HIERARCHY
    def generate_mesoscopic_moments(self, moment=2, symbolic_rates=True, as_system=True):
        """
        Mesoscopic moment equations up to total order 'moment' in powers
        <prod_w n_w^{c_w}>.

        Parameters
        ----------
        moment : int
            Maximum total order of the moment equations.
        symbolic_rates : bool
            If True, use symbols z0, z1, ... for the microscopic rates.
            If False, substitute exact rationals.
        as_system : bool
            If True, return a single matrix sympy.Eq; if False, a list
            of scalar sp.Eq objects.

        Returns
        -------
        sympy.Eq or list of sympy.Eq
            The moment equations.
        """
        from itertools import product

        # Enumerate targets: all moment tuples c with |c| <= moment
        targets = _enumerate_bounded_simplex(self.M, moment)

        # Pre-compute the terms of \hat{H} as (coeff, p_exp, q_exp) tuples
        H_terms = []
        for (i_r, i_p, k_idx) in self.reactions:
            z = self._get_rate(k_idx, symbolic_rates)
            qr = self.complex_vectors[i_r]
            qp = self.complex_vectors[i_p]

            # Normalisation factor 1 / prod_w Q_{w,i}!
            norm = sp.Integer(1)
            for omega in range(self.M):
                norm /= sp.factorial(int(qr[omega]))

            coeff = z * norm
            # Gain term: \hat{A}_j \hat{B}_i
            H_terms.append((coeff, list(qp), list(qr)))
            # Loss term: - \hat{A}_i \hat{B}_i
            H_terms.append((-coeff, list(qr), list(qr)))

        # 1. Build equations in falling factorials
        ff_eqs = {}
        for c in targets:
            if sum(c) == 0:
                continue

            rhs = sp.Integer(0)
            for coeff, h_p, h_q in H_terms:
                if coeff == 0:
                    continue

                wick_terms = _normal_order_product(h_p, c, self.M)

                for (p_prime, q_prime), wick_coeff in wick_terms.items():
                    q_final = tuple(q_prime[i] + h_q[i] for i in range(self.M))
                    rhs += coeff * wick_coeff * _moment_symbol(q_final, self.species)

            lhs = sp.Derivative(_moment_symbol(c, self.species), sp.Symbol("t"))
            ff_eqs[c] = sp.Eq(lhs, sp.simplify(rhs))

        # 2. Build the final equations in powers

        # Pre-build the falling-factorial -> power expansion for all
        # moments up to order moment + 1. The RHS of the falling-factorial
        # equations can contain moments one order higher than the LHS, so
        # we need to know how to expand those too.
        targets_plus = _enumerate_bounded_simplex(self.M, moment + 1)

        ff_to_power = {}
        for c in targets_plus:
            if sum(c) == 0:
                continue

            sym_ff = _moment_symbol(c, self.species, power_form=False)

            # Only expand symbols that contain a falling factorial
            if ")_" not in str(sym_ff):
                continue

            ranges = [range(1, cw+1) if cw > 0 else [0] for cw in c]

            expansion = sp.Integer(0)
            for k in product(*ranges):
                stirling_coeff = 1
                for omega in range(self.M):
                    if c[omega] > 0:
                        stirling_coeff *= sp.functions.combinatorial.numbers.stirling(
                            c[omega], k[omega], signed=True
                        )

                if stirling_coeff != 0:
                    sym_power = _moment_symbol(k, self.species, power_form=True)
                    expansion += stirling_coeff * sym_power

            ff_to_power[sym_ff] = expansion

        # Build the final equations, one per target moment
        eqs = []
        for c in targets:
            if sum(c) == 0:
                continue

            lhs = sp.Derivative(_moment_symbol(c, self.species, power_form=True),
                                sp.Symbol("t"),)
            rhs_power = sp.Integer(0)

            # Express the falling-factorial moments in terms of the power
            # moments via Stirling numbers of the second kind, then
            # substitute the power expansions of the falling factorials
            # that appear in the RHS
            ranges = [range(1, cw+1) if cw > 0 else [0] for cw in c]

            for k in product(*ranges):
                stirling_coeff = 1
                for omega in range(self.M):
                    if c[omega] > 0:
                        stirling_coeff *= sp.functions.combinatorial.numbers.stirling(
                            c[omega], k[omega]
                        )

                if stirling_coeff == 0:
                    continue
                if k not in ff_eqs:
                    continue

                rhs_ff = ff_eqs[k].rhs
                # Substitute the falling factorials in the RHS with their
                # power equivalents
                rhs_ff_power = rhs_ff
                for sym_ff, sym_power_expr in ff_to_power.items():
                    rhs_ff_power = rhs_ff_power.subs(sym_ff, sym_power_expr)

                rhs_power += stirling_coeff * rhs_ff_power

            eqs.append(sp.Eq(lhs, sp.simplify(rhs_power)))

        if as_system:
            return _eqs_to_system(eqs)
        return eqs

    def print_mesoscopic_moments(self, moment=2, symbolic_rates=True):
        """
        Mesoscopic moment hierarchy up to total order 'moment', as a
        single matrix equation.

        Uses power moments <prod_w n_w^{c_w}> and the reaction rates
        z0, z1, ... (or exact rationals).

        Parameters
        ----------
        moment : int
            Maximum total order of the moment equations.
        symbolic_rates : bool
            If True, use symbols z0, z1, ... for the microscopic rates.
            If False, substitute exact rationals.

        Returns
        -------
        sympy.Eq
            The moment system as a single matrix equation.
        """
        return self.generate_mesoscopic_moments(moment, symbolic_rates, as_system=True)