from physionet_sepsis.load import load_data, save
from physionet_sepsis.preprocess import split
from physionet_sepsis.report import report_missingness, summarize_all


def main():
    data = load_data()
    train, test = split(data)
    summarize_all(data, train, test)
    report_missingness(data)
    save(data, train, test)


if __name__ == "__main__":
    main()
