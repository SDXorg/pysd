Complementary Projects
======================

The most valuable component for better integrating models with *basically anything else* is a standard language for communicating the structure of those models. That language is `XMILE <http://www.iseesystems.com/community/support/XMILE.aspx>`_. The draft specifications for this have been finalized and the standard should be approved in the next few months.

A Python library for analyzing system dynamics models called the `Exploratory Modeling and Analysis (EMA) Workbench <https://emaworkbench.readthedocs.io>`_ developed by Erik Pruyt and Jan Kwakkel at TU Delft. This package implements a variety of analysis methods that are unique to dynamic models, and could work very tightly with PySD.

An web-based app called `Simlin <https://simlin.com/>`_ created by Bobby Powers exists as a standalone SD engine. Allows building models and exporting them to XMILE output.

The `Behavior Analysis and Testing Software (BATS) <https://proceedings.systemdynamics.org/2014/proceed/papers/P1211.pdf>`_ developed by Gönenç Yücel includes a really neat method for categorizing behavior modes and exploring parameter space to determine the boundaries between them.

The `SDQC library <https://sdqc.readthedocs.io>`_ developed by Eneko Martin Martinez may be used to check the quality of the data imported by Vensim models from spreadsheet files.

The `excels2vensim library <https://excels2vensim.readthedocs.io>`_, also developed by Eneko Martin Martinez, aims to simplify the incorporation of equations from external data into Vensim.

`PySD.jl <https://github.com/SDXorg/PySD.jl>`_ is the Julia package behind the :doc:`julia_builder`. It runs translated models without Python, and it also lets you write models by hand in a Julia modelling language and export them as `ModelingToolkit <https://docs.sciml.ai/ModelingToolkit/>`_ code.

`PySDStudio <https://github.com/rogersamso/PySDStudio.jl>`_, developed by Roger Samsó, is a stock-and-flow editor for PySD.jl models. It edits, runs and plots models in the browser, and keeps hand-written model files as their authors wrote them.
