// Optional accelerator for cursors.py. The caller supplies its loaded libclang C API.
#include <clang-c/Index.h>
#include <unordered_map>
#include <vector>

struct Pending {
    std::vector<CXCursor> cursors;
    bool failed = false;
};

static CXChildVisitResult append_child(CXCursor child, CXCursor, CXClientData data) noexcept {
    auto &pending = *static_cast<Pending *>(data);
    try {
        pending.cursors.push_back(child);
        return CXChildVisit_Continue;
    } catch (...) {
        pending.failed = true;
        return CXChildVisit_Break;
    }
}

extern "C" int collect_reference_cursors(
    CXCursor root, int (*check_file)(CXFile), int (*keep_cursor)(CXCursor),
    decltype(&clang_visitChildren) visit_children, decltype(&clang_getCursorLocation) location,
    decltype(&clang_getInstantiationLocation) instantiation, decltype(&clang_isCursorDefinition) is_definition
) noexcept {
    try {
        Pending pending;
        std::unordered_map<CXFile, bool> local_files;
        visit_children(root, append_child, &pending);
        while (!pending.failed && !pending.cursors.empty()) {
            CXCursor cursor = pending.cursors.back();
            pending.cursors.pop_back();
            CXFile file = nullptr;
            instantiation(location(cursor), &file, nullptr, nullptr, nullptr);
            if (!file) continue;
            auto entry = local_files.find(file);
            if (entry == local_files.end()) {
                int inside = check_file(file);
                if (inside < 0) return -1;
                entry = local_files.emplace(file, inside != 0).first;
            }
            if (!entry->second) continue;
            if (cursor.kind == CXCursor_CallExpr ||
                (cursor.kind == CXCursor_FunctionDecl && is_definition(cursor))) {
                if (!keep_cursor(cursor)) return -1;
            }
            visit_children(cursor, append_child, &pending);
        }
        return pending.failed ? -1 : 0;
    } catch (...) {
        return -1;
    }
}
