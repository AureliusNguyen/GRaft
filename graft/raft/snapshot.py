class PartialSnapshot:
    def __init__(self, source):
        self.source = source
        self.chunks = []
        self.size = 0

    def add(self, offset, data):
        if offset == self.size:
            self.chunks.append(data)
            self.size += len(data)

    def text(self) -> str:
        return "".join(self.chunks)