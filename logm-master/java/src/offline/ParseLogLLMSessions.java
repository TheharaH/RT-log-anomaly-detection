package offline;

import java.io.BufferedReader;
import java.io.BufferedWriter;
import java.io.File;
import java.io.FileInputStream;
import java.io.FileWriter;
import java.io.IOException;
import java.io.InputStreamReader;
import java.io.PrintWriter;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.Hashtable;

import scale.LogParser;
import scale.LogParserImpl;
import scale.ParsedMessageWritable;

/**
 * ADDED FOR THE COMMON HDFS EVALUATION (PCA vs. LogLLM). Builds the SOSP'09
 * message count matrix from LogLLM's own session files instead of the authors'
 * released matrix, so that PCA reads exactly the dataset LogLLM uses.
 *
 * Input: LogLLM's train.csv or test.csv, written by its
 * prepareData/session_window.py from LogHub HDFS_v1 (random 80/20 split,
 * random_state=42). Columns: BlockId, Content, Label, session_length.
 *   Content = the raw messages of the block (the part after "Component: " in
 *             each HDFS.log line), in log order, joined with " ;-; ". A message
 *             that names several blocks is in each of their sessions, the same
 *             rule as offline.ParseHDFSLog (one count per block per message).
 *   Label   = LogHub anomaly_label.csv, 1 = anomaly, 0 = normal.
 *
 * Every message is parsed with the authors' parser (scale.LogParserImpl and the
 * SrcIndex message templates), exactly as offline.ParseHDFSLog does for the raw
 * log. The CSV keeps only the message part of each line, so a fixed header in
 * the HDFS log format ("081109 000000 0 INFO dfs.DataNode: ") is put in front of
 * it. The parser uses the header only for the timestamp and thread id; template
 * matching sees the message text alone. Without a header the parser would treat
 * the line as malformed and drop exception messages (LogParserImpl.parseOneLine),
 * which include message type "Exception in receiveBlock for block".
 *
 * Each CSV row becomes one row of the matrix (same row order), in the format
 * read by pca.PCATrain:   123456 c1 c2 ... c29 %blk_x
 * Columns are the 29 message types of 200nodes/col_header.txt, as in the
 * replication. Messages of other types, or that fail to parse, are not counted,
 * as in the released matrix.
 *
 * Also writes <labels out>: BlockId,Label in the same row order.
 *
 * usage: offline.ParseLogLLMSessions <train.csv|test.csv> <col_header.txt> <matrix out> <labels out>
 */
public class ParseLogLLMSessions {

	static final String SPLITTER = " ;-; ";
	static final String HEADER = "081109 000000 0 INFO dfs.DataNode: ";

	/** Reads one CSV record (RFC 4180 / pandas QUOTE_MINIMAL); null at end of file. */
	static ArrayList<String> readRecord(BufferedReader in) throws IOException {
		int c = in.read();
		if (c < 0)
			return null;
		ArrayList<String> fields = new ArrayList<String>();
		StringBuilder sb = new StringBuilder();
		boolean quoted = false;
		while (true) {
			if (quoted) {
				if (c < 0)
					throw new IOException("end of file inside a quoted field");
				if (c == '"') {
					in.mark(1);
					int d = in.read();
					if (d == '"') {
						sb.append('"');
					} else {
						quoted = false;
						if (d >= 0)
							in.reset();
					}
				} else {
					sb.append((char) c);
				}
			} else {
				if (c < 0 || c == '\n') {
					fields.add(sb.toString());
					return fields;
				} else if (c == '\r') {
					// ignore; '\n' follows
				} else if (c == ',') {
					fields.add(sb.toString());
					sb.setLength(0);
				} else if (c == '"' && sb.length() == 0) {
					quoted = true;
				} else {
					sb.append((char) c);
				}
			}
			c = in.read();
		}
	}

	static int indexOf(ArrayList<String> header, String name) {
		int i = header.indexOf(name);
		if (i < 0)
			throw new RuntimeException("column " + name + " not found in header " + header);
		return i;
	}

	public static void main(String[] args) throws Exception {
		if (args.length != 4) {
			System.err.println("usage: offline.ParseLogLLMSessions <train.csv|test.csv> <col_header.txt> <matrix out> <labels out>");
			System.exit(1);
		}
		File csv = new File(args[0]);
		File colHeader = new File(args[1]);
		File matrixOut = new File(args[2]);
		File labelsOut = new File(args[3]);

		Hashtable<Integer, Integer> keymap = ParseHDFSLog.columnMap(colHeader);
		int numTypes = new java.util.HashSet<Integer>(keymap.values()).size();
		System.err.println("message types (columns) = " + numTypes);

		BufferedReader in = new BufferedReader(new InputStreamReader(new FileInputStream(csv), "UTF-8"), 1 << 20);
		ArrayList<String> header = readRecord(in);
		int colId = indexOf(header, "BlockId"), colContent = indexOf(header, "Content"),
				colLabel = indexOf(header, "Label"), colLen = indexOf(header, "session_length");

		LogParser parser = new LogParserImpl();
		ParsedMessageWritable buf = new ParsedMessageWritable();
		PrintWriter mat = new PrintWriter(new BufferedWriter(new FileWriter(matrixOut)));
		PrintWriter lab = new PrintWriter(new BufferedWriter(new FileWriter(labelsOut)));
		lab.println("BlockId,Label");

		HashMap<Integer, Long> unknownTypes = new HashMap<Integer, Long>();
		long sessions = 0, anomalous = 0, messages = 0, parsed = 0, failed = 0, notInKeymap = 0, lengthMismatch = 0;
		long start = System.currentTimeMillis();
		ArrayList<String> rec;
		while ((rec = readRecord(in)) != null) {
			if (rec.size() == 1 && rec.get(0).length() == 0)
				continue; // blank line
			String blockId = rec.get(colId);
			String label = rec.get(colLabel);
			String content = rec.get(colContent);
			int[] v = new int[numTypes];
			int n = 0;
			int from = 0;
			while (true) {
				int to = content.indexOf(SPLITTER, from);
				String msg = (to < 0) ? content.substring(from) : content.substring(from, to);
				n++;
				boolean ok = parser.parseOneLine(HEADER + msg, buf, null);
				if (!ok || buf.getLogid() < 0) {
					failed++;
				} else {
					parsed++;
					Integer col = keymap.get(buf.getLogid());
					if (col == null) {
						notInKeymap++;
						Long c = unknownTypes.get(buf.getLogid());
						unknownTypes.put(buf.getLogid(), c == null ? 1L : c + 1);
					} else {
						v[col]++;
					}
				}
				if (to < 0)
					break;
				from = to + SPLITTER.length();
			}
			messages += n;
			if (n != Integer.parseInt(rec.get(colLen).trim()))
				lengthMismatch++;

			StringBuilder sb = new StringBuilder("123456"); // dummy timestamp, as online.FormatConvert
			for (int c : v)
				sb.append(' ').append(c);
			sb.append(" %").append(blockId);
			mat.println(sb);
			lab.println(blockId + "," + label);

			sessions++;
			if (!label.equals("0"))
				anomalous++;
			if (sessions % 50000 == 0) {
				long sec = (System.currentTimeMillis() - start) / 1000;
				System.err.println("sessions=" + sessions + " messages=" + messages + " failed=" + failed + " (" + sec + " s)");
			}
		}
		in.close();
		mat.close();
		lab.close();

		long sec = (System.currentTimeMillis() - start) / 1000;
		System.out.println("===== " + csv.getName() + " -> message count matrix =====");
		System.out.println("sessions (blocks, rows)   = " + sessions + "  (anomalous " + anomalous + ")");
		System.out.println("messages                  = " + messages);
		System.out.println("rows where messages != session_length = " + lengthMismatch);
		System.out.println("parsed (template matched) = " + parsed);
		System.out.println("failed                    = " + failed);
		System.out.printf("failed %%                  = %.3f%%%n", 100.0 * failed / Math.max(messages, 1));
		System.out.println("parsed, not one of the 29 message types = " + notInKeymap + "  (template id=count) " + unknownTypes);
		System.out.println("message types (columns)   = " + numTypes);
		System.out.println("time                      = " + sec + " s");
		System.out.println("matrix: " + matrixOut.getAbsolutePath());
		System.out.println("labels: " + labelsOut.getAbsolutePath());
	}
}
