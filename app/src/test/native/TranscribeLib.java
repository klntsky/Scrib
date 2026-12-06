package org.scrib.transcriber;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.channels.AsynchronousFileChannel;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.util.Arrays;
import java.util.Locale;

public final class TranscribeLib {
    public static final class Companion {
        static { System.loadLibrary("scrib_transcribe"); }
        static native String nativeInit();
        static native boolean nativeModelUsesVad(String path);
        static native long nativeModelLoad(String path);
        static native void nativeModelFree(long model);
        static native String nativeModelArch(long model);
        static native String[] nativeModelLanguages(long model);
        static native int nativeModelFlags(long model);
        static native long nativeSessionOpen(long model, int threads, int context);
        static native void nativeSessionClose(long session);
        static native int nativeRun(long session, long model, ByteBuffer pcm, int count,
                                    String language, String prompt, int task, long abort);
        static native String nativeFullText(long session);
        static native int nativeSegmentCount(long session);
        static native long[] nativeSegmentBounds(long session, int from);
        static native int[] nativeSegmentWordRanges(long session, int from);
        static native String nativeWordText(long session, int word);
        static native long[] nativeWordBounds(long session, int from);
        static native boolean nativeWasAborted(long session);
        static native int nativeStreamBegin(long session, long model, String language,
                                            String prompt, int task, long abort);
        static native int nativeStreamFeed(long session, ByteBuffer pcm, int count);
        static native int nativeStreamFinalize(long session);
        static native void nativeStreamReset(long session);
        static native long nativeAbortNew();
        static native void nativeAbortSet(long abort);
        static native void nativeAbortFree(long abort);
    }

    private static void require(boolean condition, String message) {
        if (!condition) throw new AssertionError(message);
    }

    private static void ok(int status) { require(status == 0, "Native status " + status); }

    private static ByteBuffer wav(Path path) throws Exception {
        ByteBuffer bytes = ByteBuffer.allocate(1_000_000).order(ByteOrder.LITTLE_ENDIAN);
        try (AsynchronousFileChannel file = AsynchronousFileChannel.open(path, StandardOpenOption.READ)) {
            long offset = 0;
            while (bytes.hasRemaining()) {
                int n = file.read(bytes, offset).get();
                if (n < 0) break;
                offset += n;
            }
        }
        bytes.flip();
        require(bytes.getInt(0) == 0x46464952 && bytes.getInt(8) == 0x45564157, "RIFF/WAVE fixture");
        bytes.position(12);
        boolean format = false;
        while (bytes.remaining() >= 8) {
            int id = bytes.getInt();
            int size = bytes.getInt();
            int start = bytes.position();
            require(size >= 0 && size <= bytes.remaining(), "Complete WAV chunk");
            if (id == 0x20746d66) {
                require(bytes.getShort(start) == 1 && bytes.getShort(start + 2) == 1 &&
                    bytes.getInt(start + 4) == 16000 && bytes.getShort(start + 14) == 16, "16k mono PCM fixture");
                format = true;
            } else if (id == 0x61746164) {
                require(format, "WAV format before data");
                ByteBuffer pcm = ByteBuffer.allocateDirect(size * 2).order(ByteOrder.nativeOrder());
                for (int i = 0; i < size / 2; i++) pcm.putFloat(bytes.getShort() / 32768f);
                return pcm.flip();
            }
            bytes.position(start + size + (size & 1));
        }
        throw new AssertionError("Missing WAV data");
    }

    private static ByteBuffer slice(ByteBuffer pcm, int start, int count) {
        return pcm.duplicate().position(start * 4).limit((start + count) * 4)
            .slice().order(ByteOrder.nativeOrder());
    }

    private static String text(long session) {
        String text = Companion.nativeFullText(session);
        return text == null ? "" : text;
    }

    public static void main(String[] args) throws Exception {
        System.out.println(Companion.nativeInit());
        ByteBuffer pcm = wav(Path.of(args[1]));
        int samples = pcm.remaining() / 4;
        require(!Companion.nativeModelUsesVad(args[0]), "GigaAM handles its own stream");
        long model = Companion.nativeModelLoad(args[0]);
        long session = 0;
        long abort = Companion.nativeAbortNew();
        try {
            require(Companion.nativeModelArch(model).contains("gigaam"), "Metadata-based routing of renamed model");
            require(Arrays.asList(Companion.nativeModelLanguages(model)).containsAll(Arrays.asList("ru", "en")), "Bilingual model");
            require((Companion.nativeModelFlags(model) & 1) != 0, "Streaming model");
            session = Companion.nativeSessionOpen(model, 2, 0);
            ok(Companion.nativeRun(session, model, pcm, samples, "en", null, 0, 0));
            String first = text(session);
            require(first.toLowerCase(Locale.ROOT).contains("fellow americans"), "Recognized JFK: " + first);
            require(Companion.nativeSegmentCount(session) > 0, "Speech has timed segments");
            long[] bounds = Companion.nativeSegmentBounds(session, 0);
            require(bounds[0] >= 0 && bounds[1] > bounds[0] && bounds[1] <= samples * 1000L / 16000, "Segment bounds in milliseconds");
            int[] ranges = Companion.nativeSegmentWordRanges(session, 0);
            long[] words = Companion.nativeWordBounds(session, 0);
            require(ranges[1] > 0 && words.length >= ranges[1] * 2, "Speech has words");
            for (int i = 0; i < words.length / 2; i++) {
                require(words[i * 2] >= 0 && words[i * 2 + 1] >= words[i * 2] && words[i * 2 + 1] <= samples * 1000L / 16000, "Word bounds");
                require(Companion.nativeWordText(session, i) != null, "Word text");
            }
            System.out.println("GigaAM: " + first);

            ok(Companion.nativeStreamBegin(session, model, null, null, 0, 0));
            for (int at = 0; at < samples; at += 1777) {
                int count = Math.min(1777, samples - at);
                ok(Companion.nativeStreamFeed(session, slice(pcm, at, count), count));
            }
            ok(Companion.nativeStreamFinalize(session));
            require(first.equals(text(session)), "Packet boundaries and final tail preserve text");

            ok(Companion.nativeStreamBegin(session, model, null, null, 0, abort));
            ok(Companion.nativeStreamFeed(session, slice(pcm, 0, 5120), 5120));
            Companion.nativeAbortSet(abort);
            require(Companion.nativeStreamFeed(session, pcm, samples) == 13, "Cancelled stream stops");
            require(Companion.nativeWasAborted(session), "Cancellation state");
            Companion.nativeStreamReset(session);
            require(Companion.nativeRun(session, model, pcm, samples, null, null, 0, abort) == 13, "Pre-cancelled run stops");

            ByteBuffer silence = ByteBuffer.allocateDirect(16000 * 4).order(ByteOrder.nativeOrder());
            ok(Companion.nativeRun(session, model, silence, 16000, null, null, 0, 0));
            require(text(session).isBlank(), "Silence does not retain prior transcript");
            require(Companion.nativeSegmentCount(session) == 0, "Silence does not retain prior segments");
            ok(Companion.nativeRun(session, model, silence, 1, null, null, 0, 0));
            require(text(session).isBlank(), "One-sample final tail");
            ok(Companion.nativeStreamBegin(session, model, null, null, 0, 0));
            ok(Companion.nativeStreamFinalize(session));
            require(text(session).isBlank(), "Empty stream");
            boolean rejected = false;
            try { Companion.nativeRun(session, model, silence, 16001, null, null, 0, 0); }
            catch (IllegalArgumentException expected) { rejected = true; }
            require(rejected, "Oversized PCM rejected before native access");
            ok(Companion.nativeRun(session, model, pcm, samples, "ru", null, 0, 0));
            require(first.equals(text(session)), "Request after cancellation/silence is independent; v4 language hint does not force language");
        } finally {
            Companion.nativeSessionClose(session);
            Companion.nativeModelFree(model);
            Companion.nativeAbortFree(abort);
        }
        boolean missingRejected = false;
        try { Companion.nativeModelLoad(args[0] + ".missing"); }
        catch (RuntimeException expected) { missingRejected = true; }
        require(missingRejected, "Missing model reports load failure");
        if (args.length > 2) {
            long legacy = Companion.nativeModelLoad(args[2]);
            long legacySession = 0;
            try {
                legacySession = Companion.nativeSessionOpen(legacy, 2, 0);
                ok(Companion.nativeRun(legacySession, legacy, pcm, samples, "en", null, 0, 0));
                require(text(legacySession).toLowerCase(Locale.ROOT).contains("fellow americans"), "Existing Whisper works alongside audio.cpp");
                System.out.println("Whisper: " + text(legacySession));
            } finally {
                Companion.nativeSessionClose(legacySession);
                Companion.nativeModelFree(legacy);
            }
        }
        System.out.println("PASS: metadata routing, inference, timestamps, packetization, cancellation, reset, silence, short/empty input, invalid buffer, load error, legacy coexistence");
    }
}
