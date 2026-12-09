#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <pybind11/eigen.h>
#include <pybind11/iostream.h>

namespace py = pybind11;

#include <MeshFEMCore/Types.hh>
#include <MeshFEMSparse/SparseMatrices.hh>
#include <MeshFEMSparse/Solvers/SPSDSystem.hh>
#include <MeshFEMSparse/Solvers/MatrixRecorder.hh>

#if MESHFEM_WITH_CATAMARI
#include <MeshFEMSparse/Solvers/CatamariFactorizer.hh>
#endif

#if __APPLE__
#include <MeshFEMSparse/Solvers/AccelerateFactorizer.hh>
#endif

#if MESHFEM_WITH_PARDISO || MESHFEM_WITH_MKL_PARDISO
#include <MeshFEMSparse/Solvers/PardisoFactorizer.hh>
#endif

#include "bind_nd_partition.hh"

using namespace MeshFEM;

PYBIND11_MODULE(sparse_matrices, m) {
    m.doc() = "Sparse Representations and Solvers";

    py::module detail_module = m.def_submodule("detail");
    // Bind TripletMatrix (with getSparseCSC format, and SPSDSystem)
    // Enough to convert to scipy and solve.

    auto triplet = py::class_<Triplet<Real>>(m, "Triplet")
        .def(py::init<size_t, size_t, Real>())
        .def_readwrite("i", &Triplet<Real>::i)
        .def_readwrite("j", &Triplet<Real>::j)
        .def_readwrite("v", &Triplet<Real>::v)
    ;

    using TMatrix = TripletMatrix<Triplet<Real>>;
    auto triplet_matrix = py::class_<TMatrix>(m, "TripletMatrix", "Sparse matrix in triplet (COO) format")
        .def(py::init<size_t, size_t>(), py::arg("m") = 0, py::arg("n") = 0)
        .def_property_readonly("nnz", [](const TMatrix &A) { return A.nnz(); })
        .def_property_readonly("m", [](const TMatrix &A) { return A.m; })
        .def_property_readonly("n", [](const TMatrix &A) { return A.n; })
        .def("entries", [](const TMatrix &A) { return py::make_iterator(A.nz.cbegin(), A.nz.cend()); })
        .def("addNZ", &TMatrix::addNZ, "Add a triplet to the matrix")
        .def("reflectUpperTriangle", &TMatrix::reflectUpperTriangle, "Replace the (strict) lower triangle with a copy of the upper triangle")
        .def("diag", &TMatrix::diag, "Get the diagonal")

        .def("rowColRemoval", (void (TMatrix::*)(const std::vector<size_t> &))(&TMatrix::rowColRemoval), "Remove the rows and columns corresponding to particular variables (intended to be called on symmetric matrices)") // py::overload_cast fails

        .def("sumRepeated", &TMatrix::sumRepeated, "Compress the matrix by summing together all the entries with the same row, column index")
        .def("apply", &TMatrix::apply<Eigen::VectorXd>, "Apply the sparse matrix to a vector")
        .def("compressedColumn", [](TMatrix &Atrip) {
            Eigen::SparseMatrix<double, Eigen::ColMajor> A(Atrip.m, Atrip.n);
            A.setFromTriplets(Atrip.nz.begin(), Atrip.nz.end());
            return A;
        })
        .def("dump",       &TMatrix::dump)
        .def("dumpBinary", &TMatrix::dumpBinary)
        .def("readBinary", &TMatrix::readBinary)
    ;

    using _Sys = SPSDSystem<Real>;
    auto spsd_system = py::class_<_Sys>(m, "SPSDSystem", "A (constrained) SPSD system that can be solved for several different right-hand sides.")
        .def(py::init<TMatrix>(), py::arg("K"))
        .def(py::init<TMatrix, TMatrix, const std::vector<Real>>(), py::arg("K"), py::arg("C"), py::arg("C_rhs"))
        .def("fixVariables", py::overload_cast<const std::vector<size_t> &, const std::vector<double> &, bool>(&_Sys::fixVariables), py::arg("fixedVars"), py::arg("fixedVarValues"), py::arg("keepFactorization") = false)
        .def("setForceSupernodal", &_Sys::setForceSupernodal, "Configure whether to force CHOLMOD to always use the supernodal algorithm (useful to reliably detect indefinite matrices)")
        .def("solve", [](_Sys &sys, Eigen::VectorXd &b) {
                Eigen::VectorXd soln;
                sys.solve(b, soln);
                return soln;})
        ;

    using SMode = SuiteSparseMatrix::SymmetryMode;
    py::enum_<SMode>(m, "SymmetryMode")
        .value("NONE",           SMode::NONE)
        .value("UPPER_TRIANGLE", SMode::UPPER_TRIANGLE)
        .value("LOWER_TRIANGLE", SMode::LOWER_TRIANGLE)
        ;

    using SymmetryModePicklingType = std::underlying_type_t<SMode>;
    auto ss_matrix = py::class_<SuiteSparseMatrix, std::shared_ptr<SuiteSparseMatrix>>(m, "SuiteSparseMatrix", "Sparse matrix in a Suite Sparse-compatible compressed column format")
        .def(py::init<TMatrix>(), py::arg("tripletMatrix"),     "Construct from triplet matrix")
        .def(py::init<std::string>(), py::arg("bin_dump_path"), "Load from binary dump file")
        .def(py::init<>(),                                      "Construct empty matrix")
        .def_readwrite("m",    &SuiteSparseMatrix::m)
        .def_readwrite("n",    &SuiteSparseMatrix::n)
        .def_readwrite("nz",   &SuiteSparseMatrix::nz)

        .def_property("Ap", [](SuiteSparseMatrix &A) { return py::array_t<SuiteSparse_long>(A.Ap.size(), A.Ap.data(), /* owner = */ py::cast(A)); }, [](SuiteSparseMatrix &A, const std::vector<SuiteSparse_long> &Ap) { A.Ap = Ap; }, "Offsets into Ai/Ax of the entries for each column")
        .def_property("Ax", [](SuiteSparseMatrix &A) { return py::array_t<            Real>(A.Ax.size(), A.Ax.data(), /* owner = */ py::cast(A)); }, [](SuiteSparseMatrix &A, const std::vector<            Real> &Ax) { A.Ax = Ax; }, "Values of nonzero entries")
        .def_readwrite("Ai", &SuiteSparseMatrix::Ai, "Row indices of nonzero entries")

        .def("setZero",        &SuiteSparseMatrix::template setZero<false>)
        .def("fill",           &SuiteSparseMatrix::fill)
        .def("setIdentity",    &SuiteSparseMatrix::setIdentity, py::arg("preserveSparsity"))
        .def("trace",          &SuiteSparseMatrix::trace)
        .def("transpose",      &SuiteSparseMatrix::transpose)
        .def("toSymmetryMode", &SuiteSparseMatrix::toSymmetryMode)
        .def("expandSparsityPattern", [](SuiteSparseMatrix &Asp,
                                         size_t block_size) {
                if      (block_size == 1) return Asp;
                else if (block_size == 2) return Asp.template expandSparsityPattern<2>();
                else if (block_size == 3) return Asp.template expandSparsityPattern<3>();
                else throw std::runtime_error("Unsupported block size");
            })
        .def("addNZ", (size_t (SuiteSparseMatrix::*)(SuiteSparse_long, SuiteSparse_long, const double &))(&SuiteSparseMatrix::addNZ<double>), "Add a triplet to the matrix; entry must already exist in sparsity pattern") // py::overload_cast fails
        .def("setFromTMatrix", [&](SuiteSparseMatrix &smat, TMatrix &tmat) { smat.setFromTMatrix(tmat); } /* work around pybind11 error */ )
        .def("getTripletMatrix", &SuiteSparseMatrix::getTripletMatrix)
        .def("rowColRemoval", [&](SuiteSparseMatrix &smat, const std::vector<size_t> &indices) {
                    std::vector<bool> shouldRemove(smat.n, false);
                    for (size_t i : indices) shouldRemove[i] = true;
                    smat.rowColRemoval([&shouldRemove](size_t i) { return shouldRemove[i]; });
                })
        .def_readwrite("symmetry_mode", &SuiteSparseMatrix::symmetry_mode)
        .def("apply", [](const SuiteSparseMatrix &mat, const Eigen::VectorXd &vec, bool transpose) {
                    return mat.apply(vec, transpose);
                }, py::arg("vec"), py::arg("transpose") = false)
        .def(py::pickle([](const SuiteSparseMatrix &mat) { return py::make_tuple(mat.m, mat.n, mat.nz, mat.Ap, mat.Ai, mat.Ax, static_cast<SymmetryModePicklingType>(mat.symmetry_mode)); },
                        [](const py::tuple &t) {
                        if ((t.size() != 6) && (t.size() != 7)) throw std::runtime_error("Invalid state!");
                        SuiteSparseMatrix result(t[0].cast<SuiteSparse_long>(), t[1].cast<SuiteSparse_long>());
                        result.nz = t[2].cast<SuiteSparse_long>();
                        result.Ap = t[3].cast<std::vector<SuiteSparse_long>>();
                        auto Ai = t[4].cast<std::vector<SuiteSparse_long>>(); // std::vector for backwards compatibility
                        result.Ai.resize(Ai.size());
                        result.Ai = Eigen::Map<const decltype(result.Ai)>(Ai.data(), Ai.size());
                        result.Ax = t[5].cast<std::vector<double>>();
                        // For backwards compatibility with pickled files
                        // written before we fixed the missing symmetry mode...
                        if (t.size() == 6) {
                            if (result.m == result.n) {
                                std::cerr << "WARNING: symmetry mode was not pickled; assuming upper triangle symmetry for square matrix" << std::endl;
                                result.symmetry_mode = SuiteSparseMatrix::SymmetryMode::UPPER_TRIANGLE;
                            }
                            else {
                                std::cerr << "WARNING: symmetry mode was not pickled; assuming no symmetry for rectangular matrix" << std::endl;
                                result.symmetry_mode = SuiteSparseMatrix::SymmetryMode::NONE;
                            }
                        }
                        else {
                            result.symmetry_mode = static_cast<SuiteSparseMatrix::SymmetryMode>(t[6].cast<SymmetryModePicklingType>());
                        }
                        return result;
                    }))
        .def("toSciPy", [](const SuiteSparseMatrix &A) {
                py::object matrix_type = py::module::import("scipy.sparse").attr("csc_matrix");
                py::array data(A.Ax.size(), A.Ax.data());
                py::array outerIndices(A.Ap.size(), A.Ap.data());
                py::array innerIndices(A.Ai.size(), A.Ai.data());

                return matrix_type(
                    std::make_tuple(data, innerIndices, outerIndices),
                    std::make_pair(A.m, A.n));
            })
        .def_static("fromSciPy", [](const py::object &A_scipy) {
                py::array data = A_scipy.attr("data");
                py::array_t<SuiteSparse_long> outerIndices = A_scipy.attr("indptr").cast<py::array_t<SuiteSparse_long>>();
                py::array_t<SuiteSparse_long> innerIndices = A_scipy.attr("indices").cast<py::array_t<SuiteSparse_long>>();

                if (!data.dtype().is(py::dtype::of<double>())) throw std::runtime_error("Data type must be double");

                size_t m, n;
                std::tie(m, n) = A_scipy.attr("shape").cast<std::pair<size_t, size_t>>();
                assert(n + 1 == outerIndices.size());

                auto result = std::make_shared<SuiteSparseMatrix>(m, n);
                result->Ap.resize(outerIndices.size());
                result->Ai.resize(innerIndices.size());
                result->Ax.resize(data.size());

                auto dt = data.unchecked<double>();
                std::copy(outerIndices.data(), outerIndices.data() + outerIndices.size(), result->Ap.begin());
                std::copy(innerIndices.data(), innerIndices.data() + innerIndices.size(), result->Ai.begin());
                std::copy(dt.data(), dt.data() + data.size(), result->Ax.begin());
                return result;
            })
        .def("solve", [&](SuiteSparseMatrix &smat, const Eigen::VectorXd &b) {
                if (smat.symmetry_mode != SuiteSparseMatrix::SymmetryMode::UPPER_TRIANGLE)
                    throw std::runtime_error("Only symmetric matrices are currently supported");
                CholmodFactorizer factors;
                factors.factorize(smat);
                Eigen::VectorXd x;
                factors.solve(b, x);
                return x;
            })
        .def("dump",       &SuiteSparseMatrix::dump)
        .def("dumpBinary", &SuiteSparseMatrix::dumpBinary)
        .def("readBinary", &SuiteSparseMatrix::readBinary)
        ;

    ////////////////////////////////////////////////////////////////////////////
    // Solvers
    ////////////////////////////////////////////////////////////////////////////
    py::enum_<CholeskyProvider>(m, "CholeskyProvider")
        .value("CHOLMOD",  CholeskyProvider::CHOLMOD)
        .value("CHOLMODNative", CholeskyProvider::CHOLMODNative)
#if MESHFEM_WITH_CATAMARI
        .value("Catamari",         CholeskyProvider::Catamari)
        .value("CatamariNative", CholeskyProvider::CatamariNative)
        .value("CatamariNesdis",   CholeskyProvider::CatamariNesdis)
        .value("CatamariNesdisParallel", CholeskyProvider::CatamariNesdisParallel)
        .value("CatamariNesdisReuse", CholeskyProvider::CatamariNesdisReuse)
        .value("CatamariMetis",    CholeskyProvider::CatamariMetis)
        .value("CatamariAMD",      CholeskyProvider::CatamariAMD)
#if MESHFEM_WITH_SCOTCH
        .value("CatamariScotch",   CholeskyProvider::CatamariScotch)
#endif
        .value("CatamariAdaptive", CholeskyProvider::CatamariAdaptive)
#if CATAMARI_OPENMP
        .value("CatamariLegacy", CholeskyProvider::CatamariLegacy)
#endif // CATAMARI_OPENMP
#endif // MESHFEM_WITH_CATAMARI
#if MESHFEM_WITH_MKL_PARDISO || MESHFEM_WITH_PARDISO
        .value("PARDISO", CholeskyProvider::PARDISO)
#endif
#if __APPLE__
        .value("Accelerate", CholeskyProvider::Accelerate)
#endif
        ;

    using CFB = CholeskyFactorizerBase;
    py::class_<CFB::NDOrdering>(m, "NDOrdering")
        .def_readonly("CParent", &CFB::NDOrdering::CParent)
        .def_readonly("CMember", &CFB::NDOrdering::CMember)
        .def_readonly("blockSize", &CFB::NDOrdering::blockSize);

    bindNDPartition(m);

    py::class_<CFB> pyCFB(detail_module, "CholeskyFactorizerBase");
    py::enum_<CFB::FactorizationType>(pyCFB, "FactorizationType")
        .value("None",     CFB::FactorizationType::None)
        .value("Symbolic", CFB::FactorizationType::Symbolic)
        .value("Numeric",  CFB::FactorizationType::Numeric)
        ;

    pyCFB
        // Return an owning snapshot; it remains valid after another analysis.
        .def_property_readonly("ndOrdering", [](const CFB &c) { return c.ndOrdering(); })
        .def("m", &CFB::m)
        .def("n", &CFB::n)
        .def("m_reduced",    &CFB::m_reduced)
        .def("n_reduced",    &CFB::n_reduced)
        .def("hasFixedVars", &CFB::hasFixedVars)
        .def("getFixedVars", &CFB::getFixedVars)
        .def("factorizeSymbolic", [](CFB &c, const SuiteSparseMatrix &mat, const std::vector<size_t> &pinnedVars) { c.factorizeSymbolic(mat, pinnedVars); }, py::arg("mat"), py::arg("pinnedVars") = std::vector<size_t>())
        .def("factorizeSymbolic", [](CFB &c, const BlockCSCHessianBase &mat, const std::vector<size_t> &pinnedVars) { c.factorizeSymbolic(mat, pinnedVars); }, py::arg("mat"), py::arg("pinnedVars") = std::vector<size_t>())
        .def("factorizeNumeric", [](CFB &c, const SuiteSparseMatrix &mat, bool isInTryCatch) { c.factorizeNumeric(mat, isInTryCatch); }, py::arg("mat"), py::arg("isInTryCatch") = false)
        .def("factorizeNumeric", [](CFB &c, const BlockCSCHessianBase &mat, bool isInTryCatch) { c.factorizeNumeric(mat, isInTryCatch); }, py::arg("mat"), py::arg("isInTryCatch") = false)
        .def("factorizeNumericWithShift", [](CFB &c, const SuiteSparseMatrix &A, double sigma                            , bool isInTryCatch) { c.factorizeNumericWithShift(A, sigma   , isInTryCatch); }, py::arg("mat"), py::arg("sigma")              , py::arg("isInTryCatch") = false)
        .def("factorizeNumericWithShift", [](CFB &c, const SuiteSparseMatrix &A, double sigma, const SuiteSparseMatrix &B, bool isInTryCatch) { c.factorizeNumericWithShift(A, sigma, B, isInTryCatch); }, py::arg("mat"), py::arg("sigma"), py::arg("B"), py::arg("isInTryCatch") = false)
        .def("factorize", [](CFB &c, const SuiteSparseMatrix &mat, const std::vector<size_t> &pinnedVars, bool isInTryCatch) {
                    c.factorize(mat, pinnedVars, isInTryCatch); }, py::arg("mat"), py::arg("pinnedVars") = std::vector<size_t>(), py::arg("isInTryCatch") = false)
        .def("clearFactors", &CFB::clearFactors)
        .def("resetAnalysisPhaseTemporalCache", &CFB::resetAnalysisPhaseTemporalCache)
        .def("checkPosDef",  &CFB::checkPosDef)
        .def("getFactorNNZ",    &CFB::getFactorNNZ)
        .def("getFlopEstimate", &CFB::getFlopEstimate)
        .def("hasFactorization", [](const CFB &c, CFB::FactorizationType type) { return c.hasFactorization(type); }, py::arg("type"))
        .def("solve", [](const CFB &c, Eigen::VectorXd &rhs) { return c.solve(rhs); }, py::arg("rhs"))
        .def("provider", &CFB::provider)
        .def("writeSolveTimers", &CFB::writeSolveTimers)
        ;

#if MESHFEM_WITH_CHOLMOD
    using CF = CholmodFactorizer;
    py::class_<CF, CFB> pyCF(detail_module, "CholmodFactorizer");
    py::enum_<CF::OrderingMethod>(pyCF, "OrderingMethod")
        .value("Native", CF::OrderingMethod::Native)
        .value("Nesdis", CF::OrderingMethod::Nesdis)
        .value("Metis", CF::OrderingMethod::Metis)
        .value("AMD", CF::OrderingMethod::AMD);
    pyCF.def_property("orderingMethod", &CF::getOrderingMethod, &CF::setOrderingMethod);
#endif
#if MESHFEM_WITH_CATAMARI
    using CatF = CatamariFactorizer;
    py::class_<CatF, CFB> pyCatF(detail_module, "CatamariFactorizer");
#ifndef MESHFEM_USE_LEGACY_CATAMARI
    pyCatF.def_property("identityPinning", &CatF::getIdentityPinning, &CatF::setIdentityPinning);
    pyCatF.def_property("diagonalPerturbationEpsilon", &CatF::getDiagonalPerturbationEpsilon,
                        &CatF::setDiagonalPerturbationEpsilon,
                        "Relative diagonal perturbation epsilon used during conversion-plan injection.");
    pyCatF.def("getInversePermutation", &CatF::getInversePermutation,
              "Final new-to-old permutation of reduced scalar variables, including amalgamation; available after symbolic analysis.");
#endif
    pyCatF.def("getUseLeftLooking", &CatF::getUseLeftLooking)
          .def("setUseLeftLooking", &CatF::setUseLeftLooking, py::arg("useLeftLooking"))
          .def("getUseBlockAccel", &CatF::getUseBlockAccel)
          .def("setUseBlockAccel", &CatF::setUseBlockAccel, py::arg("useBlockAccel"))
          .def("setCollectIndefinitenessStats", &CatF::setCollectIndefinitenessStats, py::arg("collect") = true)
          .def("writeSupernodeStats", &CatF::writeSupernodeStats, py::arg("path"))
          .def("configureSolveProfile", &CatF::configureSolveProfile, py::arg("enabled"), py::arg("maxDepth") = -1, py::arg("minWidth") = 0)
          .def("resetSolveProfile", &CatF::resetSolveProfile)
          .def("writeSolveProfile", &CatF::writeSolveProfile, py::arg("path"))
          ;
    py::enum_<CatF::OrderingMethod>(pyCatF, "OrderingMethod")
        .value("Native", CatF::OrderingMethod::Native)
        .value("Catamari",             CatF::OrderingMethod::Catamari)
        .value("CholmodNesdis",        CatF::OrderingMethod::CholmodNesdis)
        .value("CholmodNesdisParallel", CatF::OrderingMethod::CholmodNesdisParallel)
        .value("Metis",                CatF::OrderingMethod::Metis)
        .value("AMD",                  CatF::OrderingMethod::AMD)
        .value("Adaptive",             CatF::OrderingMethod::Adaptive)
        .value("Scotch",               CatF::OrderingMethod::Scotch)
        .value("AccelerateMetis",      CatF::OrderingMethod::AccelerateMetis)
        .value("PardisoMetis",         CatF::OrderingMethod::PardisoMetis)
        .value("PardisoParallelMetis", CatF::OrderingMethod::PardisoParallelMetis)
        ;
    pyCatF.def_readwrite("orderingMethod", &CatF::orderingMethod);
    pyCatF.def_property("temporalReuseMaxSeparatorGrowth", &CatF::temporalReuseMaxSeparatorGrowth, &CatF::setTemporalReuseMaxSeparatorGrowth,
                       "Rebuild when the sum of squared separator sizes exceeds this multiple of the last full rebuild (default 1.10). Use 0 to disable or a finite value >= 1.");
    pyCatF.def_property("temporalReuseMaxWorkGrowth", &CatF::temporalReuseMaxWorkGrowth, &CatF::setTemporalReuseMaxWorkGrowth,
                       "Retry with a fresh ordering when estimated factorization work exceeds this multiple of the last full rebuild (default 1.25). Use 0 to disable or a finite value >= 1.");
    pyCatF.def_property("temporalReusePeriod", &CatF::temporalReusePeriod, &CatF::setTemporalReusePeriod,
                       "Allow P incremental analyses after each full ordering rebuild, then rebuild on the next call. Every full rebuild restarts the allowance, regardless of its trigger. 0 disables reuse; 1 allows one reuse. Failed ordering calls do not consume the allowance.");
    pyCatF.def_property("use_camd_repair", &CatF::useCAMDRepair, &CatF::setUseCAMDRepair,
                       "Reuse within-separator ordering, appending promoted vertices; refresh CAMD after subtree/full ND. Default false; requires temporal reuse.");
    pyCatF.def_property("temporalReusePromotionDepth", &CatF::temporalReusePromotionDepth, &CatF::setTemporalReusePromotionDepth,
                       "Separator promotion: 0 disables, -1 permits all levels, positive d permits LCA depth < d (root depth 0). Requires a nonzero temporalReusePeriod.");
#if MESHFEM_WITH_CHOLMOD
    pyCatF.def_property_readonly("temporalReuseStatistics", [](const CatF &f) {
        const auto &s = f.temporalReuseStatistics();
        py::dict result;
        result["growth_rebuild"] = s.growth_rebuild;
        result["separator_growth"] = s.separator_growth;
        result["separator_size_squared"] = s.separator_size_squared;
        result["attempted_promoted_vertices"] = s.attempted_promoted_vertices;
        result["full_rebuild"] = s.full_rebuild;
        result["graph_vertices"] = s.graph_vertices;
        result["recomputed_subtrees"] = s.recomputed_subtrees;
        result["repartitioned_vertices"] = s.repartitioned_vertices;
        result["promoted_vertices"] = s.promoted_vertices;
        result["camd_repaired"] = s.camd_repaired;
        result["nd_seconds"] = s.nd_seconds;
        const auto &w = f.temporalReuseWorkStatistics();
        result["work_rebuild"] = w.work_rebuild;
        result["work_growth"] = w.work_growth;
        result["estimated_work"] = w.estimated_work;
        result["rejected_analysis_seconds"] = w.rejected_analysis_seconds;
        return result;
    });
#endif
#endif

#if __APPLE__
    using AF = AccelerateFactorizer;
    py::class_<AF, CFB> pyAF(detail_module, "AccelerateFactorizer");
    pyAF.def("getUseBlockAccel", &AF::getUseBlockAccel)
        .def("setUseBlockAccel", &AF::setUseBlockAccel, py::arg("useBlockAccel"))
        ;
    py::enum_<AF::OrderingMethod>(pyAF, "OrderingMethod")
        .value("Metis",      AF::OrderingMethod::Metis)
        .value("AMD",        AF::OrderingMethod::AMD)
        .value("Nesdis",     AF::OrderingMethod::Nesdis)
        .value("CholmodNesdisParallel", AF::OrderingMethod::CholmodNesdisParallel)
        .value("CholmodAMD", AF::OrderingMethod::CholmodAMD)
        ;
    pyAF.def_readwrite("orderingMethod", &AF::orderingMethod);
#endif

#if MESHFEM_WITH_MKL_PARDISO || MESHFEM_WITH_PARDISO
    using PF = PardisoFactorizer;
    py::class_<PF, CFB> pyPF(detail_module, "PardisoFactorizer");
    pyPF.def("getUseBlockAccel", &PF::getUseBlockAccel)
        .def("setUseBlockAccel", &PF::setUseBlockAccel, py::arg("useBlockAccel"))
        ;
    py::enum_<PF::OrderingMethod>(pyPF, "OrderingMethod")
        .value("Metis",         PF::OrderingMethod::Metis)
        .value("AMD",           PF::OrderingMethod::AMD)
        .value("ParallelMetis", PF::OrderingMethod::ParallelMetis)
        .value("CholmodNesdis", PF::OrderingMethod::CholmodNesdis)
        .value("CholmodAMD",    PF::OrderingMethod::CholmodAMD)
        ;
    pyPF.def_readwrite("orderingMethod", &PF::orderingMethod);
#endif

    m.def("CholeskyFactorizer", [](CholeskyProvider p, bool singlePrecision) { return make_cholesky_factorizer(p, singlePrecision); },
          py::arg("provider") = get_default_cholesky_provider(), py::arg("singlePrecision") = false,
          "Construct a Cholesky factorizer. singlePrecision supports Accelerate and modern Catamari; inputs and outputs remain double precision.");

    m.def("recordMatrices", [](const std::string &directory, bool symbolic, bool numeric) { return g_matrixRecorder.recordMatrices(directory, symbolic, numeric); }, py::arg("directory"), py::arg("symbolic") = true, py::arg("numeric") = true,
          "Start recording matrices to the given directory. Recording of symbolic or numeric matrices can optionally be disabled.");
    m.def("stopRecordingMatrices", []() { g_matrixRecorder.stopRecordingMatrices(); });
    m.def("resetRecorderIDs", []() { g_matrixRecorder.resetIDs(); });
}
