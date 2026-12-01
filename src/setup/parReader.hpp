#if !defined(nekrs_parreader_hpp_)
#define nekrs_parreader_hpp_

#include "nrs.hpp"
#include "inipp.hpp"

// overrides: "section.key" -> value, written into the parsed file before it is interpreted
void parRead(inipp::Ini *par, const std::string& setupFile, MPI_Comm comm, setupAide &options,
             const std::vector<std::pair<std::string, std::string>> &overrides = {});
void parEcho();

#endif
