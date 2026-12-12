package com.doyoung.stockanalyst;

import android.annotation.SuppressLint;
import android.app.Activity;
import android.app.AlertDialog;
import android.content.ActivityNotFoundException;
import android.content.Context;
import android.content.Intent;
import android.content.SharedPreferences;
import android.graphics.Color;
import android.graphics.Typeface;
import android.net.Uri;
import android.os.Bundle;
import android.text.InputType;
import android.view.Gravity;
import android.view.View;
import android.view.Window;
import android.webkit.WebResourceError;
import android.webkit.WebResourceRequest;
import android.webkit.WebSettings;
import android.webkit.WebView;
import android.webkit.WebViewClient;
import android.widget.Button;
import android.widget.EditText;
import android.widget.FrameLayout;
import android.widget.LinearLayout;
import android.widget.TextView;
import android.widget.Toast;

import java.util.Locale;

/**
 * 나만의 주식 애널리스트 — 전체 화면 WebView 앱.
 *
 * BuildConfig.APP_URL(빌드 시 -PAPP_URL=...로 지정, 기본값 있음)을 불러온다.
 * 화면을 못 열면(주소 변경·서버 잠듦 등) 서버 주소를 직접 바꿀 수 있는 안내 화면을 띄우고,
 * 바꾼 주소는 기기에 저장해 다음 실행부터 그 주소를 쓴다.
 * 같은 도메인 링크는 앱 안에서, 외부 링크는 기본 브라우저로 넘긴다. 뒤로가기는 웹 히스토리.
 */
public class MainActivity extends Activity {

    private static final String BG = "#0b0f17";
    private static final String PREFS = "stock_analyst_prefs";
    private static final String KEY_URL = "app_url";

    private WebView web;
    private LinearLayout errorView;
    private TextView errorText;
    private SharedPreferences prefs;
    private String appHost = "";
    private long lastBackPressed = 0L;

    @SuppressLint("SetJavaScriptEnabled")
    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);

        Window win = getWindow();
        win.setStatusBarColor(Color.parseColor(BG));
        win.setNavigationBarColor(Color.parseColor(BG));
        prefs = getSharedPreferences(PREFS, Context.MODE_PRIVATE);

        web = new WebView(this);
        web.setBackgroundColor(Color.parseColor(BG));
        web.setOverScrollMode(View.OVER_SCROLL_NEVER);

        WebSettings s = web.getSettings();
        s.setJavaScriptEnabled(true);
        s.setDomStorageEnabled(true);
        s.setDatabaseEnabled(true);
        s.setUseWideViewPort(true);
        s.setLoadWithOverviewMode(true);
        s.setSupportZoom(false);
        s.setBuiltInZoomControls(false);
        s.setMediaPlaybackRequiresUserGesture(false);
        s.setAllowFileAccess(false);
        s.setAllowContentAccess(false);
        s.setJavaScriptCanOpenWindowsAutomatically(false);
        s.setMixedContentMode(WebSettings.MIXED_CONTENT_NEVER_ALLOW);
        s.setCacheMode(WebSettings.LOAD_DEFAULT);

        web.setWebViewClient(new WebViewClient() {
            @Override
            public boolean shouldOverrideUrlLoading(WebView view, WebResourceRequest request) {
                return openOutsideIfNeeded(request.getUrl());
            }

            @SuppressWarnings("deprecation")
            @Override
            public boolean shouldOverrideUrlLoading(WebView view, String url) {
                return openOutsideIfNeeded(Uri.parse(url));
            }

            @Override
            public void onReceivedError(WebView view, WebResourceRequest request, WebResourceError error) {
                if (request != null && request.isForMainFrame()) {
                    showError("인터넷 연결을 확인해 주세요.\n서버가 잠들어 있으면 첫 화면이 1분 정도 걸릴 수 있습니다.");
                }
            }

            @SuppressWarnings("deprecation")
            @Override
            public void onReceivedError(WebView view, int errorCode, String description, String failingUrl) {
                showError("인터넷 연결을 확인해 주세요.\n서버가 잠들어 있으면 첫 화면이 1분 정도 걸릴 수 있습니다.");
            }
        });

        FrameLayout root = new FrameLayout(this);
        root.setBackgroundColor(Color.parseColor(BG));
        root.addView(web, new FrameLayout.LayoutParams(
                FrameLayout.LayoutParams.MATCH_PARENT, FrameLayout.LayoutParams.MATCH_PARENT));
        root.addView(buildErrorView(), new FrameLayout.LayoutParams(
                FrameLayout.LayoutParams.MATCH_PARENT, FrameLayout.LayoutParams.MATCH_PARENT));
        setContentView(root);

        if (savedInstanceState != null) {
            web.restoreState(savedInstanceState);
        } else {
            loadApp();
        }
    }

    /** 현재 서버 주소(사용자가 바꾼 값이 있으면 그 값)로 화면을 연다. */
    private void loadApp() {
        String url = prefs.getString(KEY_URL, BuildConfig.APP_URL);
        appHost = hostOf(url);
        errorView.setVisibility(View.GONE);
        web.setVisibility(View.VISIBLE);
        web.loadUrl(url);
    }

    private View buildErrorView() {
        errorView = new LinearLayout(this);
        errorView.setOrientation(LinearLayout.VERTICAL);
        errorView.setGravity(Gravity.CENTER);
        errorView.setBackgroundColor(Color.parseColor(BG));
        errorView.setPadding(dp(28), dp(28), dp(28), dp(28));
        errorView.setVisibility(View.GONE);

        TextView title = new TextView(this);
        title.setText("페이지를 열 수 없습니다");
        title.setTextColor(Color.parseColor("#eceef3"));
        title.setTextSize(20);
        title.setTypeface(Typeface.DEFAULT_BOLD);
        title.setGravity(Gravity.CENTER);
        errorView.addView(title);

        errorText = new TextView(this);
        errorText.setTextColor(Color.parseColor("#828b9b"));
        errorText.setTextSize(13);
        errorText.setGravity(Gravity.CENTER);
        errorText.setPadding(0, dp(12), 0, dp(20));
        errorView.addView(errorText);

        Button retry = new Button(this);
        retry.setText("다시 시도");
        retry.setOnClickListener(v -> loadApp());
        errorView.addView(retry, new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.WRAP_CONTENT, LinearLayout.LayoutParams.WRAP_CONTENT));

        Button change = new Button(this);
        change.setText("서버 주소 변경");
        change.setOnClickListener(v -> showUrlDialog());
        LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.WRAP_CONTENT, LinearLayout.LayoutParams.WRAP_CONTENT);
        lp.topMargin = dp(8);
        errorView.addView(change, lp);

        return errorView;
    }

    private void showError(String message) {
        if (errorView == null) return;
        errorText.setText(message);
        web.setVisibility(View.INVISIBLE);
        errorView.setVisibility(View.VISIBLE);
    }

    /** 웹사이트 주소를 직접 바꾸는 창. 저장하면 바로 그 주소로 다시 연다. */
    private void showUrlDialog() {
        final EditText input = new EditText(this);
        input.setInputType(InputType.TYPE_CLASS_TEXT | InputType.TYPE_TEXT_VARIATION_URI);
        input.setText(prefs.getString(KEY_URL, BuildConfig.APP_URL));
        input.setSelection(input.getText().length());
        input.setPadding(dp(16), dp(8), dp(16), dp(8));

        new AlertDialog.Builder(this)
                .setTitle("서버 주소")
                .setMessage("앱이 열 웹사이트 주소를 입력해 주세요. (예: https://내주소.onrender.com)")
                .setView(input)
                .setPositiveButton("저장", (dialog, which) -> {
                    String url = input.getText().toString().trim();
                    if (!url.matches("(?i)^https?://.+")) {
                        Toast.makeText(this, "http:// 또는 https://로 시작하는 주소를 입력해 주세요.",
                                Toast.LENGTH_LONG).show();
                        return;
                    }
                    if (url.endsWith("/")) url = url.substring(0, url.length() - 1);
                    prefs.edit().putString(KEY_URL, url).apply();
                    loadApp();
                })
                .setNegativeButton("취소", null)
                .show();
    }

    /** 같은 호스트(http/https)면 앱 안에서 열고, 아니면 외부 앱(브라우저·메일·전화)으로 넘긴다. */
    private boolean openOutsideIfNeeded(Uri uri) {
        if (uri == null) return false;
        String scheme = uri.getScheme() == null ? "" : uri.getScheme().toLowerCase(Locale.ROOT);
        String host = uri.getHost() == null ? "" : uri.getHost();

        if (("http".equals(scheme) || "https".equals(scheme)) && host.equalsIgnoreCase(appHost)) {
            return false; // WebView가 그대로 로드
        }
        try {
            startActivity(new Intent(Intent.ACTION_VIEW, uri));
        } catch (ActivityNotFoundException e) {
            Toast.makeText(this, "열 수 있는 앱이 없습니다.", Toast.LENGTH_SHORT).show();
        }
        return true;
    }

    private static String hostOf(String url) {
        try {
            String h = Uri.parse(url).getHost();
            return h == null ? "" : h;
        } catch (Exception e) {
            return "";
        }
    }

    private int dp(int v) {
        return Math.round(v * getResources().getDisplayMetrics().density);
    }

    @Override
    protected void onSaveInstanceState(Bundle outState) {
        super.onSaveInstanceState(outState);
        if (web != null) web.saveState(outState);
    }

    @Override
    public void onBackPressed() {
        if (errorView != null && errorView.getVisibility() == View.VISIBLE) {
            super.onBackPressed();
            return;
        }
        if (web != null && web.canGoBack()) {
            web.goBack();
            return;
        }
        long now = System.currentTimeMillis();
        if (now - lastBackPressed < 2000L) {
            super.onBackPressed();
        } else {
            lastBackPressed = now;
            Toast.makeText(this, "한 번 더 누르면 앱을 종료합니다.", Toast.LENGTH_SHORT).show();
        }
    }

    @Override
    protected void onPause() {
        if (web != null) web.onPause();
        super.onPause();
    }

    @Override
    protected void onResume() {
        super.onResume();
        if (web != null) web.onResume();
    }

    @Override
    protected void onDestroy() {
        if (web != null) {
            web.loadUrl("about:blank");
            web.destroy();
            web = null;
        }
        super.onDestroy();
    }
}
