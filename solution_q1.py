
import itertools

class Factor:
    def __init__(self, variables, table):
        self.variables = variables
        self.table = table


# Define the factors for the Bayesian network

P_B = Factor(["B"], {("T",): 0.001, ("F",): 0.999})

P_E = Factor(["E"], {("T",): 0.002, ("F",): 0.998})

P_J_A = Factor(["J", "A"], {("T", "T"): 0.9, ("F", "T"): 0.1, ("T", "F"): 0.05, ("F", "F"): 0.95})

P_M_A = Factor(["M", "A"],{("T", "T"): 0.7, ("F", "T"): 0.3, ("T", "F"): 0.01, ("F", "F"): 0.99})

P_A_BE = Factor(["A", "B", "E"], {("T", "T", "T"): 0.95, ("F", "T", "T"): 0.05, ("T", "T", "F"): 0.94, ("F", "T", "F"): 0.06, ("T", "F", "T"): 0.29, ("F", "F", "T"): 0.71, ("T", "F", "F"): 0.001, ("F", "F", "F"): 0.999})


# restrict a factor to a specific value for a variable
def restrict(factor, variable, value):
    nVar = factor.variables[:]
    nVar.remove(variable)
    nTab = {}

    for assignment, prob in factor.table.items():
        if assignment[factor.variables.index(variable)] == value:
            nAsm = list(assignment)
            del nAsm[factor.variables.index(variable)]
            nTab[tuple(nAsm)] = prob

    return Factor(nVar, nTab)


# multiply two factors together
def multiply(factor1, factor2):
    nVar = list(set(factor1.variables) | set(factor2.variables))
    nTab = {}

    # iterate over possible assignments
    for assignment in itertools.product(["T", "F"], repeat = len(nVar)):
        prob1 = factor1.table[tuple(dict(zip(nVar, assignment))[var] for var in factor1.variables)]
        prob2 = factor2.table[tuple(dict(zip(nVar, assignment))[var] for var in factor2.variables)]

        # store the product
        nTab[assignment] = prob1 * prob2

    return Factor(nVar, nTab)


# eliminate a variable from a factor
def eliminate(factor, variable):
    nVar = factor.variables[:]
    nVar.remove(variable)
    nTab = {}

    # iterate over assignments
    for assignment, prob in factor.table.items():
        reduced = list(assignment)
        # remove the variable
        del reduced[factor.variables.index(variable)]

        reduced = tuple(reduced)
        if reduced not in nTab:
            nTab[reduced] = 0

        nTab[reduced] += prob

    return Factor(nVar, nTab)


# normalize a factor: probs = 1
def normalize(factor):
    nTab = {}

    for key, value in factor.table.items():
        nTab[key] = value / sum(factor.table.values())

    return Factor(factor.variables, nTab)


# compute P(B | J=T)
def main():    
    # P(B | J=T)

    # restrict P(J | A) to J=T
    P_J_A_r = restrict(P_J_A, "J", "T")

    # eliminate A from P(A | B, E)
    P_A_BE_mA = multiply(P_A_BE, P_J_A_r)

    P_A_BE_eA = eliminate(P_A_BE_mA, "A")

    # eliminate E from P(A | B, E) and P(E)
    P_A_BE_mE = multiply(P_A_BE_eA, P_E)
    P_A_BE_eEA = eliminate(P_A_BE_mE, "E")

    # multiply factors
    P_B_J = multiply(P_B, P_A_BE_eEA)

    # normalize P(B | J) to get P(B | J=T)
    P_B_JT = normalize(P_B_J)

    # print result
    print("P(B | J = T):\n")
    for assignment, prob in P_B_JT.table.items():
        print(f"P(B = {assignment} | J = T) = {prob:.6f}")
    

if __name__ == "__main__":
    main()