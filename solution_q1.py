
import itertools

class Factor:
    def __init__(self, variables, table):
        self.variables = variables
        self.table = table


# Define the factors for the Bayesian network

P_B = Factor(['B'], {('T',): 0.001, ('F',): 0.999})

P_E = Factor(['E'], {('T',): 0.002, ('F',): 0.998})

P_J_given_A = Factor(['J', 'A'], 
                    {('T', 'T'): 0.9, ('F', 'T'): 0.1, 
                    ('T', 'F'): 0.05, ('F', 'F'): 0.95})

P_M_given_A = Factor(['M', 'A'],
                    {('T', 'T'): 0.7, ('F', 'T'): 0.3, 
                    ('T', 'F'): 0.01, ('F', 'F'): 0.99})

P_A_given_B_E = Factor(['A', 'B', 'E'], 
                        {('T', 'T', 'T'): 0.95, ('F', 'T', 'T'): 0.05,
                        ('T', 'T', 'F'): 0.94, ('F', 'T', 'F'): 0.06,
                        ('T', 'F', 'T'): 0.29, ('F', 'F', 'T'): 0.71,
                        ('T', 'F', 'F'): 0.001, ('F', 'F', 'F'): 0.999})


# Restrict a factor to a specific value for a variable
def restrict(factor, variable, value):
    index = factor.variables.index(variable)

    new_vars = factor.variables[:]
    new_vars.remove(variable)

    new_table = {}

    for assignment, prob in factor.table.items():
        if assignment[index] == value:
            new_assignment = list(assignment)
            del new_assignment[index]
            new_table[tuple(new_assignment)] = prob

    return Factor(new_vars, new_table)


# Multiply two factors together
def multiply(factor1, factor2):
    new_vars = list(set(factor1.variables) | set(factor2.variables))

    new_table = {}

    for assignment in itertools.product(['T', 'F'], repeat = len(new_vars)):
        assignment_dict = dict(zip(new_vars, assignment))

        prob1 = factor1.table[tuple(assignment_dict[var] for var in factor1.variables)]
        prob2 = factor2.table[tuple(assignment_dict[var] for var in factor2.variables)]

        new_table[assignment] = prob1 * prob2

    return Factor(new_vars, new_table)


# Eliminate a variable from a factor by summing over its values
def eliminate(factor, variable):
    index = factor.variables.index(variable)

    new_vars = factor.variables[:]
    new_vars.remove(variable)

    new_table = {}

    for assignment, prob in factor.table.items():
        reduced = list(assignment)
        del reduced[index]

        reduced = tuple(reduced)

        if reduced not in new_table:
            new_table[reduced] = 0

        new_table[reduced] += prob

    return Factor(new_vars, new_table)


# Normalize a factor so that the probabilities sum to 1
def normalize(factor):
    total = sum(factor.table.values())

    new_table = {}

    for key, value in factor.table.items():
        new_table[key] = value / total

    return Factor(factor.variables, new_table)


# Main function to compute the desired probability
def main():    
    # P(B | J=T)

    # Restrict P(J | A) to J=T
    P_J_given_A_restricted = restrict(P_J_given_A, 'J', 'T')

    # Eliminate A from P(A | B, E)
    P_A_given_B_E_multiplied_A = multiply(P_A_given_B_E, P_J_given_A_restricted)

    P_A_given_B_E_eliminated_A = eliminate(P_A_given_B_E_multiplied_A, 'A')

    # Eliminate E from P(A | B, E) and P(E)
    P_A_given_B_E_multiplied_E = multiply(P_A_given_B_E_eliminated_A, P_E)
    P_A_given_B_E_eliminated_E_A = eliminate(P_A_given_B_E_multiplied_E, 'E')

    # Multiply the factors together
    joint_factor = multiply(P_B, P_A_given_B_E_eliminated_E_A)

    # Normalize the joint factor to get P(B | J=T)
    P_B_given_J_T = normalize(joint_factor)

    # Print the result
    print("P(B | J = T):\n")
    for assignment, prob in P_B_given_J_T.table.items():
        print(f"P(B = {assignment} | J = T) = {prob:.6f}")
    

if __name__ == "__main__":
    main()