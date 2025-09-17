import matplotlib
matplotlib.use("agg") 
import matplotlib.pyplot as plt

if __name__ == "__main__":

    from handlers.report import Report
    r = Report()
    r.generate_report()

    # from handlers.analytics import Analytics
    # ann = Analytics()
    # ann.load_portfolio_file('.//files/myportfolio.csv')
    # ann.load_data()
    # ann.load_benchmark('^NSEI')
    # print(ann.data)


    

