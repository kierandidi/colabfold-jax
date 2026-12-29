# Original-model CIFs

These are saved outputs from [Boltz 2.2.1](https://github.com/jwohlwend/boltz/tree/b1ebfc46ecf57f5414e0d1a6f9027bbb122c53bc).
The upstream CLI ran on CPU in PyTorch 2.8 with seed 1, three recycles,
200 steps, one sample, no custom kernels, no workers and the local structure
cache. The manifest pins the checkpoint, the annotated input digests and
the saved coordinates. The reference contains neither weights nor code
from the network.

The stock YAML uses an empty MSA and implicit adjacent peptide links.
The crambin cases retain the disulfide restraints. The two template cases
supply the original template and the translated backbone-only template,
respectively. Chain IDs and residue numbers were restored after checking
the residue names and the order of the chains.

The untemplated crambin sample has a bad disulfide. The integrity test
verifies that the scorer still reports it. It remains a failure when
assessing a candidate with the same error. The other three references
pass the geometry checks.
