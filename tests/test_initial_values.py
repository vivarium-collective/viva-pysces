"""Species initial values survive PySCeS' SBML import in the right unit.

PySCeS copies an SBML initial value across without converting it: in a concentration
model a species declared by initialAmount started at that amount, and in an amount model
(any hasOnlySubstanceUnits species) a species declared by initialConcentration started at
NaN. Every case here has A and B at concentration 5 in compartment ``c``.
"""
import math

import pytest

pytest.importorskip("pysces")

from process_bigraph import allocate_core

from viva_pysces.processes import PyscesFullReportUTCStep


def _sbml(size, b_decl, b_hosu):
    return f"""<?xml version="1.0" encoding="UTF-8"?>
<sbml xmlns="http://www.sbml.org/sbml/level3/version2/core" level="3" version="2">
  <model id="m">
    <listOfCompartments><compartment id="c" size="{size}" spatialDimensions="3" constant="true"/></listOfCompartments>
    <listOfSpecies>
      <species id="A" compartment="c" initialConcentration="5" hasOnlySubstanceUnits="false" boundaryCondition="false" constant="false"/>
      <species id="B" compartment="c" {b_decl} hasOnlySubstanceUnits="{b_hosu}" boundaryCondition="false" constant="false"/>
    </listOfSpecies>
    <listOfParameters><parameter id="k" value="0.1" constant="true"/></listOfParameters>
    <listOfReactions>
      <reaction id="JA" reversible="false"><listOfReactants><speciesReference species="A" stoichiometry="1" constant="true"/></listOfReactants>
        <kineticLaw><math xmlns="http://www.w3.org/1998/Math/MathML"><apply><times/><ci>k</ci><ci>A</ci></apply></math></kineticLaw></reaction>
      <reaction id="JB" reversible="false"><listOfReactants><speciesReference species="B" stoichiometry="1" constant="true"/></listOfReactants>
        <kineticLaw><math xmlns="http://www.w3.org/1998/Math/MathML"><apply><times/><ci>k</ci><ci>B</ci></apply></math></kineticLaw></reaction>
    </listOfReactions>
  </model>
</sbml>"""


def _run(tmp_path, monkeypatch, sbml):
    monkeypatch.setenv("PBG_PYSCES_CACHE", str(tmp_path / "cache"))
    p = tmp_path / "m.xml"
    p.write_text(sbml, encoding="utf-8")
    t, cols, rows = PyscesFullReportUTCStep({}, core=allocate_core()).simulate(str(p), 10.0, 2)
    return {c: (float(rows[0][i]), float(rows[-1][i])) for i, c in enumerate(cols)}


def test_initial_amount_in_a_concentration_model_starts_at_its_concentration(tmp_path, monkeypatch):
    r = _run(tmp_path, monkeypatch, _sbml(2, 'initialAmount="10"', "false"))
    # The rate k*X is an amount per time, so the concentration decays as 5*exp(-k*t/V).
    assert r["A"] == pytest.approx((5.0, 5 * math.exp(-0.05 * 10)))
    assert r["B"] == pytest.approx((5.0, 5 * math.exp(-0.05 * 10)))


def test_amount_model_in_a_unit_compartment_has_no_nan_initial_values(tmp_path, monkeypatch):
    r = _run(tmp_path, monkeypatch, _sbml(1, 'initialAmount="5"', "true"))
    assert r["A"] == pytest.approx((5.0, 5 * math.exp(-0.1 * 10)))
    assert r["B"] == pytest.approx((5.0, 5 * math.exp(-0.1 * 10)))


def test_amount_model_with_a_concentration_species_is_refused(tmp_path, monkeypatch):
    with pytest.raises(RuntimeError, match="'A' is a concentration in a compartment of size 2"):
        _run(tmp_path, monkeypatch, _sbml(2, 'initialAmount="10"', "true"))


def test_substance_only_species_alone_is_unchanged(tmp_path, monkeypatch):
    sbml = _sbml(2, 'initialAmount="10"', "true").replace(
        '<species id="A" compartment="c" initialConcentration="5" hasOnlySubstanceUnits="false"',
        '<species id="A" compartment="c" initialAmount="10" hasOnlySubstanceUnits="true"')
    r = _run(tmp_path, monkeypatch, sbml)
    # substance-only: the rate k*B acts on the amount, so it decays as exp(-k*t); reported as a concentration
    assert r["B"] == pytest.approx((5.0, 5 * math.exp(-0.1 * 10)))
