pyRS Example Use
################

Materials processing leaves a characteristic impact on the microstructural and lattice evolution of materials. HIDRA allows materials scientist and research’s with a tool to probe how material joining/manufacturing impacts the residual stress evolution. Often minimizing stresses is critical for advancing manufacturing knowhow. The example here are data measured from a rolled plate of aluminum to demonstrate how materials processing effects stresses in the plate.

Launch pyRS
===========

Launch the pyRS graphical interface to load the peak fitting UI.

.. code-block::

  PYTHONPATH=$PWD:$PYTHONPATH python scripts/pyrsplot

.. image:: ../figures/startup.png
  :width: 400
  :alt: pyrsplot startup window

Peak Fitting
============

Select the peak fitting option to launch the peak fitting UI. Reminder overview of the UI interface:

.. image:: ../figures/peak_overview.svg
  :width: 800
  :alt: Peak Fitting overview

Load measured data
------------------
After the UI loads, select the "Browse Exp. Data File" to select one of the three hidraprojectfiles in the example folder in the pyRS home directory "example/HB2B_2246.h5, example/HB2B_2247.h5, and example/HB2B_2251.h5". These three files represent data for the LD, TD, and ST directions.

Fitting measured data using pyRS
--------------------------------

Graphically define a fit window over the peak of interest. Double click in the x_left (87.0), x_right (92.5), and Label (Al_311). Save the fit range for later use. See below for an example of what the UI should look like before Fitting. After saving the range, click the "Fit Peak(s)" button to start the peak fitting process.

.. image:: ../figures/Example_Fit.png
  :width: 800
  :alt: example fit

Below are examples of peak fits that use a single an multiple fit windows.

.. image:: ../figures/Fit_2246.png
  :width: 800
  :alt: Fit of run 2646

.. image:: ../figures/Fit_2247.png
  :width: 800
  :alt: Fit of run 2647

.. image:: ../figures/Fit_2251.png
  :width: 800
  :alt: Fit of run 2651

Save Project Files
------------------
After fitting, save the results using either "File/Save" or "File/Save As" to save a new hidraprojectfile. Note that the hidraprojectfiles are not write protected and you can overwrite prior peak fitting results.

Stress Analysis
===============

Select the Stress/Strain Calculation option to launch the stress analysis UI. Reminder overview of the UI interface:

.. image:: ../figures/stress_overview.svg
  :width: 800
  :alt: Stress Analysis overivew

Load Project Files
------------------
Load the HB2B_2246.h5 as e11, HB2B_2247.h5 as e22, and HB2B_2251.h5 as e33.

  .. image:: ../figures/Stress_Load.png
    :width: 800
    :alt: load project files

Define Material Parameters
--------------------------

Enter 174 as the Youngs Modulus and 0.3 Poisson's ratio.

  .. image:: ../figures/Stress_Define_Material.png
    :width: 800
    :alt: define materials

Enter 1.22161 as the d0 with 0 as the estimated standard deviation. The next section explains where this value comes
from.

Determine d0 from a force balance
---------------------------------

Strain is measured relative to the stress-free lattice spacing :math:`d_0`:

.. math::

   \varepsilon_{ii} = \frac{d_{ii} - d_0}{d_0}, \qquad i = 1, 2, 3

and, for an isotropic material with Young's modulus :math:`E` and Poisson's ratio :math:`\nu`, the stress is

.. math::

   \sigma_{11} = \frac{E}{1+\nu} \left[ \varepsilon_{11} + \frac{\nu}{1-2\nu}
                 \left( \varepsilon_{11} + \varepsilon_{22} + \varepsilon_{33} \right) \right]

An error in :math:`d_0` adds the same stress to every point, so :math:`d_0` must be determined for the sample. When no
stress-free reference was measured, a **force balance** can supply it: a bar that carries no external load has no net
force through any cross-section, so its longitudinal stress averages to zero over that area

.. math::

   \int_A \sigma_{11} \, dA = 0

The example data are a 14 by 32 grid of equally spaced points (about 20 by 46 mm in ``vy`` and ``vz``) at a single
``vx``. Taking ``x`` as the long axis of the bar, this is a cross-section, every point stands for the same area, and the
integral becomes the average over the points. With one :math:`d_0` for the whole bar, setting the average of
:math:`\sigma_{11}` to zero and solving for :math:`d_0` gives

.. math::

   d_0 = \frac{(1-\nu) \, \bar{d}_{11} + \nu \left( \bar{d}_{22} + \bar{d}_{33} \right)}{1+\nu}

where :math:`\bar{d}_{ii}` is the average d-spacing over the points of direction :math:`i`, obtained from the fitted
peak centres with Bragg's law, :math:`d = \lambda / (2 \sin\theta)`. Young's modulus cancels.

For this example, with :math:`\nu = 0.3`:

======================  ==========  ====================
Direction               Run         :math:`\bar{d}` (Å)
======================  ==========  ====================
11 (longitudinal)       2246        1.221601
22 (transverse)         2247        1.221633
33 (short transverse)   2251        1.221604
======================  ==========  ====================

which gives :math:`d_0` = 1.22161 Å.

The method is only as good as its assumptions. Check them before using it on your own data:

* The points must cover the whole cross-section. If they stop short of the surfaces, the average is not the net force.
  Here, dropping the two outer rings of points moves :math:`d_0` to 1.22168 Å, about 60 microstrain.
* The component balanced must be normal to the measured plane (here :math:`\sigma_{11}`). The averages of
  :math:`\sigma_{22}` and :math:`\sigma_{33}` are not constrained by this plane.
* :math:`d_0` must be uniform. A weld, where the composition varies, needs a position-dependent :math:`d_0`.
* Points with unequal areas must be weighted by their areas.

  .. image:: ../figures/Stress_Define_d0.png
    :width: 800
    :alt: define d0

After defining the Materials properties and d0, the user can now visualize the determine stresses by changing what is plotted (Define Visualization in overview). The user can switch between the 11, 22, and 33 components of the stress/strain.

  .. image:: ../figures/Stress_Final.png
    :width: 800
    :alt: visualize stress strain

Figures of the data can be exported for use in reports, or the stress/strain grid can be exported and plotted outside of pyRS.
