package offline;

import java.io.BufferedReader;
import java.io.BufferedWriter;
import java.io.File;
import java.io.FileInputStream;
import java.io.FileReader;
import java.io.FileWriter;
import java.io.InputStreamReader;
import java.io.PrintWriter;
import java.util.HashMap;
import java.util.Hashtable;
import java.util.LinkedHashMap;
import java.util.LinkedHashSet;
import java.util.Map.Entry;
import java.util.regex.Matcher;
import java.util.regex.Pattern;
import java.util.zip.GZIPInputStream;

import org.apache.lucene.document.Document;
import org.apache.lucene.index.IndexReader;

import index.IndexConstants;
import scale.LogParser;
import scale.LogParserImpl;
import scale.ParsedMessageWritable;

/**
 * ADDED FOR THE SOSP'09 REPLICATION. Paper steps 2 and 3 run locally:
 *
 *   Step 2, log parsing (Section 3): every console log line is parsed with the
 *     authors' parser, scale.LogParserImpl (stream constructor, no Hadoop). It
 *     queries the Lucene reverse index of message templates extracted from the
 *     Hadoop source code (the output of step 1, shipped as
 *     demobuild/data/online1/SrcIndex) and accepts the best hit whose regular
 *     expression matches the whole message.
 *     -> prints parsing accuracy (Table 6).
 *
 *   Step 3, message count vectors (Section 4.2, Algorithm 1, steps 2-3): messages
 *     are grouped by the identifier block_id, the identifier the paper's
 *     Algorithm 1 selected for HDFS (Section 6.3). For each group, the number of
 *     messages of each type is counted.
 *     -> writes the count matrix in the format read by pca.PCATrain.
 *
 *     Note: the released 200nodes/rawTFVector.txt has 575,139 rows, of which 78
 *     are duplicates whose "id" includes exception text (a parser quirk on
 *     message type 14). This class extracts the clean block id, so it produces
 *     one row per distinct block (575,061 for the full log). Message types that
 *     are not among the 29 columns (e.g. template 372, "BLOCK* ask # to
 *     delete #") are not counted, as in the released matrix.
 *
 * In the paper both steps run as Hadoop map-reduce jobs (scale.MsgCount). This
 * class calls the same parser in a single process, so no cluster is needed.
 *
 * Columns: the 29 message types of the released matrix, in the order of
 * 200nodes/col_header.txt. Each column is linked to its template in SrcIndex by
 * comparing regular expressions (they are identical strings), so the rebuilt
 * matrix has the same column order as rawTFVector.txt. (The keymap.bin of the
 * online demo uses a different column order and is not used here.)
 *
 * Configuration: the parser reads conf/config.xml from the working directory
 * (conf.ConfUtil). conf/proj_hdfs_sosp09.xml sets the log format (type 5 =
 * Hadoop) and the location of SrcIndex.
 *
 * usage: offline.ParseHDFSLog <sorted.log.gz | log file> <col_header.txt> <output matrix> [max lines]
 */
public class ParseHDFSLog {

	static final Pattern BLOCK_ID = Pattern.compile("blk_-?[0-9]+");

	/** template id (Lucene field "seq") -> column, by matching col_header.txt to SrcIndex */
	static Hashtable<Integer, Integer> columnMap(File colHeader) throws Exception {
		BufferedReader hr = new BufferedReader(new FileReader(colHeader));
		String[] cols = hr.readLine().split("\t");
		hr.close();
		HashMap<String, Integer> regexToCol = new HashMap<String, Integer>();
		for (int j = 0; j < cols.length; j++)
			regexToCol.put(cols[j].replaceFirst("^[0-9]+\\.", "").trim(), j);

		Hashtable<Integer, Integer> map = new Hashtable<Integer, Integer>();
		IndexReader reader = IndexReader.open(IndexConstants.SRC_INDEX_DIR);
		for (int i = 0; i < reader.maxDoc(); i++) {
			if (reader.isDeleted(i))
				continue;
			Document d = reader.document(i);
			Integer col = regexToCol.get(d.get("regexpr").trim());
			if (col != null)
				map.put(Integer.parseInt(d.get("seq")), col);
		}
		reader.close();
		if (new java.util.HashSet<Integer>(map.values()).size() != cols.length)
			throw new RuntimeException("only " + map.size() + " of " + cols.length
					+ " message types found in " + IndexConstants.SRC_INDEX_DIR);
		System.err.println("template id -> column: " + map);
		return map;
	}

	public static void main(String[] args) throws Exception {
		if (args.length < 3) {
			System.err.println("usage: offline.ParseHDFSLog <log file (.gz ok)> <col_header.txt> <output matrix> [max lines]");
			System.exit(1);
		}
		File logFile = new File(args[0]);
		File colHeader = new File(args[1]);
		File outFile = new File(args[2]);
		long maxLines = args.length > 3 ? Long.parseLong(args[3]) : Long.MAX_VALUE;

		Hashtable<Integer, Integer> keymap = columnMap(colHeader);
		int numTypes = new java.util.HashSet<Integer>(keymap.values()).size();
		System.err.println("message types (columns) = " + numTypes);

		BufferedReader in;
		if (logFile.getName().endsWith(".gz")) {
			in = new BufferedReader(new InputStreamReader(new GZIPInputStream(new FileInputStream(logFile)), "ISO-8859-1"));
		} else {
			in = new BufferedReader(new FileReader(logFile));
		}

		LogParser parser = new LogParserImpl();
		ParsedMessageWritable buf = new ParsedMessageWritable();

		// block id -> message count vector (insertion order kept)
		LinkedHashMap<String, int[]> groups = new LinkedHashMap<String, int[]>();
		HashMap<Integer, Long> unknownTypes = new HashMap<Integer, Long>();

		long total = 0, parsed = 0, failed = 0, withBlock = 0, notInKeymap = 0;
		long start = System.currentTimeMillis();
		String line;
		while ((line = in.readLine()) != null && total < maxLines) {
			if (line.trim().length() == 0)
				continue;
			total++;
			boolean ok = parser.parseOneLine(line, buf, null);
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
					// the identifier value is the block id itself. A message variable can
					// carry more text than the id (e.g. "blk_x java.io.IOException: ...")
					// when a template ends in (.*), so the id is extracted with a pattern.
					// One message counts ONCE per block (Algorithm 1, step 3: y_i = number
					// of messages of type i in the group), even if the id occurs twice, as in
					// "Deleting block blk_x file /mnt/.../blk_x".
					LinkedHashSet<String> idsInMessage = new LinkedHashSet<String>();
					for (String lb : buf.getLabels()) {
						Matcher bm = BLOCK_ID.matcher(lb);
						while (bm.find())
							idsInMessage.add(bm.group());
					}
					for (String id : idsInMessage) {
						int[] v = groups.get(id);
						if (v == null) {
							v = new int[numTypes];
							groups.put(id, v);
						}
						v[col]++;
					}
					boolean counted = !idsInMessage.isEmpty();
					if (counted)
						withBlock++;
				}
			}
			if (total % 500000 == 0) {
				long sec = (System.currentTimeMillis() - start) / 1000;
				System.err.println("lines=" + total + " parsed=" + parsed + " failed=" + failed
						+ " blocks=" + groups.size() + " (" + sec + " s)");
			}
		}
		in.close();

		PrintWriter out = new PrintWriter(new BufferedWriter(new FileWriter(outFile)));
		for (Entry<String, int[]> e : groups.entrySet()) {
			StringBuilder sb = new StringBuilder("123456");   // dummy timestamp, as online.FormatConvert
			for (int c : e.getValue())
				sb.append(' ').append(c);
			sb.append(" %").append(e.getKey());
			out.println(sb);
		}
		out.close();

		System.out.println("===== Log parsing (paper Table 6) =====");
		System.out.println("total log lines           = " + total);
		System.out.println("parsed (template matched) = " + parsed);
		System.out.println("failed                    = " + failed);
		System.out.printf("failed %%                  = %.3f%%%n", 100.0 * failed / Math.max(total, 1));
		System.out.println("parsed, not one of the 29 message types = " + notInKeymap + "  (template id=count) " + unknownTypes);
		System.out.println("===== Message count matrix (paper Section 4.2) =====");
		System.out.println("messages with a block_id  = " + withBlock);
		System.out.println("distinct block_ids (rows) = " + groups.size());
		System.out.println("message types (columns)   = " + numTypes);
		System.out.println("written to " + outFile.getAbsolutePath());
	}
}
