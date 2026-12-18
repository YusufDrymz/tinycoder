from pricing import calc


def checkout(prices):
    return calc(prices, 0.2)


if __name__ == "__main__":
    print(checkout([10, 5]))
