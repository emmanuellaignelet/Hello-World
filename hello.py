def factoriel(n: int) -> int:
    if n < 0:
        raise ValueError("Le factoriel est indéfini pour les entiers négatifs.")

    resultat = 1
    for i in range(2, n + 1):
        resultat *= i
    return resultat


print("hello world")

for i in range(10):
    print("Hello World")


if __name__ == "__main__":
    n = int(input("Entrez un entier naturel N : "))
    print(f"{n}! = {factoriel(n)}")
