## Computing Environment
We will need python and an IDE.
* For python, we will use python 3.1x, numpy, matplotlib, scikit-learn and some other packages. Miniconda from Anaconda is a lightweight package manager that fits the purpose of this course.
The full-fledged anaconda has a GUI interface and pre-installs many packages and tools (that you may not need for this course), hence make life easier. But you may feel it is not good for old low-spec computers.
* For IDE, the VSCode with python and jupyter plugins is a good option. Google Colab is also a popular option. Other options include PyCharm and Spyder.   

## Miniconda Installation
1. Download [miniconda3](https://www.anaconda.com/download/success) and install it.
2. Create a python 3.1x environment 
	- `conda create -n py311 python=3.11`
3. Activate the py311 environment
	- `conda activate py311`
4. Adding packages C11 starter code needs
	- `conda install --file pkgs.txt -c conda-forge`, where `pkg.txt` contains the following
		* numpy
		* matplotlib
		* pandas
		* scikit-learn
		* jupyter 
		* plotly
		* ipympl
	- Note: pickle5 is automatically installed for python version >= 3.8. We use pickle5.
4. Install extra IDE you like
	- `conda -c conda-forge install spyder`: spyder has a nice integration of debugger and ipython. It may feel heavy on the an old machine. It has spyder-vim and spyder-notebook plugins, but for beginners, the installations may not be as simple as the VSCode plugin installation.  

## VSCode Installation
Direct installation from Microsoft distribution instead of using conda is recommened. 
1. Download the [installation package] (https://code.visualstudio.com/download) from Microsoft directly
2. Install extensions
	- Python from Microsoft, will install
		* Python
		* Python Debugger
		* Pylance
	- Jupyter, will install
		* Jupyter
		* Jupyter Slide Show
		* Jupyter Notebook
		* Jupyter Keymap
		* Jupyter Cell Tags
	- Vim  (optional)