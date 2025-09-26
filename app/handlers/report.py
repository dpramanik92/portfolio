from PyPDF2 import PdfMerger
import os

class Report:
    def __init__(self, outputs_path="outputs"):
        self.outputs_path = outputs_path

    def merge_pdfs(self, output_filename="merged_output.pdf"):
        # Create a PDF merger object
        merger = PdfMerger()
        
        # List all PDF files in the outputs folder
        pdf_files = [f for f in os.listdir(self.outputs_path) if f.endswith('.pdf') and f != output_filename]        
        # Sort files to ensure consistent ordering
        pdf_files.sort()
        
        # Merge all PDFs
        for pdf in pdf_files:
            file_path = os.path.join(self.outputs_path, pdf)
            merger.append(file_path)
        
        # Write the merged PDF to a file
        output_path = os.path.join(self.outputs_path, output_filename)
        merger.write(output_path)
        merger.close()

    def generate_report(self):
        from app.handlers.macro import Macros
        from app.handlers.benchmark import BenchMark
        from app.handlers.analytics import Analytics
        from app.handlers.portfolio import Portfolio

        # from report import Report

        mac = Macros(window=1000)

        # Macros panel
        macros_data = mac.prepare_macros_data(terms=('US 10Y', 'US 3m'))
        mac.plot_macros(macros_data)

        # Comparison panel
        compare_data = mac.prepare_macro_compare_data(period=60, shift_days_past=10, momentum_scale=(4, 12))
        mac.plot_macro_compare(compare_data)

        # m = Macros()
        # m.plot_macros()
        # m.plot_macro_compare()

        bm = BenchMark()
        bm.plot_metrics()
        port = Portfolio()
        port.load_portfolio_file('.//files/myportfolio.csv')
        port.load_data()
        ann = Analytics(port)
        ann.plot_analytics()

        self.merge_pdfs()
        
