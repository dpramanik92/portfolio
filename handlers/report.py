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
        from handlers.macro import Macros
        from handlers.benchmark import BenchMark
        # from report import Report

        m = Macros()
        m.plot_macros()
        m.plot_macro_compare()
        bm = BenchMark()
        bm.plot_metrics()   

        self.merge_pdfs()
        
