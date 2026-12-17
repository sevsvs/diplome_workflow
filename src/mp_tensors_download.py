from mp_api.client import MPRester
from emmet.core.summary import HasProps
with MPRester("EzYZwVTPUOFX1wz8qBWIEYUXI4EWE22L", monty_decode=False, use_document_model=False) as mpr:
    docs_elasticity = mpr.materials.summary._search(
        has_props = [HasProps.elasticity], fields=["material_id", "bulk_modulus.vrh", "shear_modulus.vrh", "homogeneous_poisson", "energy_above_hull"]
    )

print(docs_elasticity)