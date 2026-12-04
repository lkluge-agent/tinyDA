MCMC Sampler
============

.. toctree::
   :maxdepth: 2
   :caption: Contents:
   
.. autosummary::
    :nosignatures:
    
    tinyDA.sample

MCMC sampler
------------

.. autofunction:: tinyDA.sample

Resuming
--------

Sampling that stopped early (a failed model evaluation, Ctrl-C, the end of a
job's wall time) is continued with :func:`tinyDA.resume`. See
:doc:`checkpoint`.
