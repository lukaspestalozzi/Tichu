// Small helpers for value equality. Not exported from the package.

/// True when [a] and [b] hold equal elements in the same order.
bool listEquals<T>(List<T>? a, List<T>? b) {
  if (identical(a, b)) return true;
  if (a == null || b == null || a.length != b.length) return false;
  for (var i = 0; i < a.length; i++) {
    if (a[i] != b[i]) return false;
  }
  return true;
}

/// True when [a] and [b] hold equal lists in the same order.
bool nestedListEquals<T>(List<List<T>?> a, List<List<T>?> b) {
  if (identical(a, b)) return true;
  if (a.length != b.length) return false;
  for (var i = 0; i < a.length; i++) {
    if (!listEquals(a[i], b[i])) return false;
  }
  return true;
}

/// A hash of the elements of [list], in order.
int listHash<T>(List<T>? list) => list == null ? 0 : Object.hashAll(list);

/// A hash of the lists in [list], in order.
int nestedListHash<T>(List<List<T>?> list) =>
    Object.hashAll(list.map(listHash));
