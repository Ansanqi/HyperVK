from figure_common import plot_gene_correlation


if __name__ == "__main__":
    for path in plot_gene_correlation("SIRT1"):
        print(path)

